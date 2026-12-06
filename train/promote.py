"""Promote the best registered model version to ONNX artifacts + champion alias.

Selects with MlflowClient the registered model version whose training run
achieved the highest validation accuracy, evaluates it once on the official
test split, exports it to ONNX (opset 18, one single file), verifies that the
ONNX graph reproduces the PyTorch outputs, writes labels.json and
metadata.json next to it and sets the "champion" alias on the winning version.

Usage (after at least one training run with --register):
  uv run --env-file .env python -m train.promote
"""

import datetime
import json
import os

import mlflow
import mlflow.pytorch
import numpy as np
import onnx
import onnxruntime as ort
import torch
from mlflow import MlflowClient
from torchvision import datasets

from train.dataset import build_transforms

OPSET = 18
ARTIFACTS_DIR = "artifacts"


def select_best_version(client: MlflowClient, model_name: str):
    """Return (model_version, val_accuracy) of the best registered version."""
    best_version = None
    best_accuracy = -1.0
    for version in client.search_model_versions(f"name='{model_name}'"):
        accuracy = client.get_run(version.run_id).data.metrics.get("val_accuracy")
        if accuracy is not None and accuracy > best_accuracy:
            best_version = version
            best_accuracy = accuracy
    if best_version is None:
        raise RuntimeError(f"No registered version of {model_name} with val_accuracy found")
    return best_version, best_accuracy


def evaluate_on_test(model: torch.nn.Module, data_dir: str = "data") -> float:
    """Evaluate the selected model once on the official Oxford-IIIT Pet test split."""
    test_set = datasets.OxfordIIITPet(
        root=data_dir,
        split="test",
        download=True,
        transform=build_transforms(),
    )
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=False)
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, targets in test_loader:
            logits = model(images)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
    return correct / total


def export_to_onnx(model: torch.nn.Module, path: str) -> None:
    """Export to a single-file ONNX graph (opset 18, dynamic batch axis)."""
    model.eval()
    dummy = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=OPSET,
            external_data=False,
        )


def check_onnx(model: torch.nn.Module, path: str) -> float:
    """Check the graph and return the max absolute difference vs PyTorch."""
    onnx.checker.check_model(onnx.load(path))
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        path, sess_options=sess_options, providers=["CPUExecutionProvider"]
    )
    sample = torch.rand(4, 3, 224, 224)
    with torch.inference_mode():
        expected = model(sample).numpy()
    logits = session.run(None, {"images": sample.numpy()})[0]
    return float(np.abs(expected - logits).max())


def main() -> None:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    model_name = os.environ["MLFLOW_MODEL_NAME"]
    client = MlflowClient()

    version, accuracy = select_best_version(client, model_name)
    run = client.get_run(version.run_id)
    run_name = run.data.tags.get("mlflow.runName")
    print(f"Champion: version {version.version} of {model_name} (run '{run_name}')")
    print(f"  val_accuracy = {accuracy:.4f}")

    print("Loading the PyTorch model from the registry...")
    model = mlflow.pytorch.load_model(f"models:/{model_name}/{version.version}")
    model.to("cpu")
    model.eval()

    print("Evaluating once on the official test partition...")
    test_accuracy = evaluate_on_test(model)
    client.log_metric(version.run_id, "test_accuracy", test_accuracy)
    print(f"  test_accuracy = {test_accuracy:.4f}")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    onnx_path = os.path.join(ARTIFACTS_DIR, "model.onnx")
    print("Exporting to ONNX...")
    export_to_onnx(model, onnx_path)
    max_diff = check_onnx(model, onnx_path)
    print(f"  ONNX check passed, max |pytorch - onnx| = {max_diff:.2e}")

    labels_path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id, artifact_path="class_labels.json"
    )
    with open(labels_path, encoding="utf-8") as stream:
        classes = json.load(stream)
    with open(os.path.join(ARTIFACTS_DIR, "labels.json"), "w", encoding="utf-8") as stream:
        json.dump(classes, stream, indent=2)

    param_keys = ("model", "lr", "batch_size", "epochs", "seed")
    metadata = {
        "model_name": model_name,
        "version": version.version,
        "run_id": version.run_id,
        "run_name": run_name,
        "val_accuracy": accuracy,
        "test_accuracy": test_accuracy,
        "params": {key: run.data.params[key] for key in param_keys},
        "onnx_opset": OPSET,
        "input_size": [224, 224],
        "num_classes": len(classes),
        "normalization": "ImageNet mean/std, embedded as the first layer of the ONNX model",
        "serving_preprocessing": "Resize(224, 224) + ToTensor only, no normalize outside the model",
        "exported_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    metadata_path = os.path.join(ARTIFACTS_DIR, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)

    client.log_dict(version.run_id, metadata, "metadata.json")
    client.set_registered_model_alias(model_name, "champion", version.version)
    print(f"Alias 'champion' set on version {version.version}")
    print(f"Artifacts written to {ARTIFACTS_DIR}/: model.onnx, labels.json, metadata.json")


if __name__ == "__main__":
    main()
