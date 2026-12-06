"""Training script for Lab 3: Oxford-IIIT Pet with MLflow tracking (Databricks).

Run one experiment (no registration):
  uv run --env-file .env python -m train.train --epochs 5
Also register the trained model in the MLflow (Unity Catalog) registry:
  uv run --env-file .env python -m train.train --epochs 5 --register

The training logic lives in run_training(config), a function that receives
the configuration, so that the Optuna search (train/search.py) reuses it
instead of duplicating it.
"""

import argparse
import json
import os
import random

import matplotlib
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train.dataset import build_dataloaders
from train.model import SUPPORTED_MODELS, build_model


def set_seeds(seed: int) -> None:
    """Seed every source of randomness used by the training loop."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _run_one_epoch(model, loader, criterion, optimizer, device: str, train: bool):
    """Run one pass over the loader; returns (mean_loss, accuracy).

    In the validation pass the optimizer is unused and gradients are
    disabled (inference_mode), which also makes it faster.
    """
    model.train(mode=train)
    total_loss = 0.0
    correct = 0
    total = 0
    gradient_context = torch.enable_grad() if train else torch.inference_mode()
    with gradient_context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                optimizer.step()
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += batch_size
    return total_loss / total, correct / total


def _plot_curves(history: dict, run_name: str) -> list:
    """Save the loss and accuracy curves as PNG files and return their paths."""
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    paths = []
    for metric, filename in (("loss", "loss.png"), ("accuracy", "accuracy.png")):
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.plot(epochs, history[f"train_{metric}"], marker="o", label=f"train {metric}")
        axis.plot(epochs, history[f"val_{metric}"], marker="o", label=f"val {metric}")
        axis.set_xlabel("epoch")
        axis.set_ylabel(metric)
        axis.set_title(f"{run_name}: {metric}")
        axis.legend()
        path = os.path.join(plots_dir, f"{run_name}_{filename}")
        figure.savefig(path)
        plt.close(figure)
        paths.append(path)
    return paths


def run_training(config: dict, nested: bool = False, register: bool = False, trial=None) -> dict:
    """Train one configuration and track everything in MLflow.

    Returns the run id and the final train/validation accuracies. When
    register is True the model is also logged and registered in the MLflow
    model registry (with an input_example so that MLflow infers and stores
    the signature that the Unity Catalog registry requires). When trial is
    given (an optuna.Trial), the per-epoch validation accuracy is reported
    to it so that Optuna's pruner can stop the run early.
    """

    set_seeds(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, num_classes, classes = build_dataloaders(config)
    model = build_model(config["model"], num_classes, config["seed"])
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=config["lr"]
    )
    run_name = f"{config['model']}_lr{config['lr']}_bs{config['batch_size']}_e{config['epochs']}"
    run_options = {"run_name": run_name}
    if nested:
        run_options["nested"] = True
    with mlflow.start_run(**run_options) as run:
        mlflow.log_params(
            {
                "model": config["model"],
                "weights": "DEFAULT (ImageNet)",
                "lr": config["lr"],
                "batch_size": config["batch_size"],
                "epochs": config["epochs"],
                "seed": config["seed"],
                "optimizer": "Adam",
                "loss": "CrossEntropyLoss",
                "frozen": "feature extractor",
                "dataset": "Oxford-IIIT-Pet trainval 80/20",
                "image_size": "224x224",
                "num_classes": num_classes,
                "device": device,
            }
        )
        history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
        for epoch in range(config["epochs"]):
            train_loss, train_accuracy = _run_one_epoch(
                model, train_loader, criterion, optimizer, device, train=True
            )
            val_loss, val_accuracy = _run_one_epoch(
                model, val_loader, criterion, optimizer, device, train=False
            )
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                },
                step=epoch,
            )

            if trial is not None:
                # Report the intermediate accuracy so the pruner can compare
                # this trial with the median of previous trials at the same
                # epoch. The MLflow run will show as FAILED, the Optuna
                # trial as PRUNED.
                trial.report(val_accuracy, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            print(
                f"[{run_name}] epoch {epoch + 1}/{config['epochs']} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_accuracy={val_accuracy:.4f}",
                flush=True,
            )
        for artifact_path in _plot_curves(history, run_name):
            mlflow.log_artifact(artifact_path)
        mlflow.log_dict(classes, "class_labels.json")
        result = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "train_accuracy": history["train_accuracy"][-1],
            "val_accuracy": history["val_accuracy"][-1],
        }
        if register:
            # Move to CPU first: the signature inference and the model
            # validation run on CPU, and the ONNX export later also starts
            # from a CPU model.
            model = model.to("cpu")
            # In MLflow 3.18 a torch.Tensor input_example is silently dropped
            # (_save_example does not support tensors), so the signature is
            # never inferred; we build it explicitly from numpy examples.
            example = torch.rand(1, 3, 224, 224)
            with torch.inference_mode():
                signature = mlflow.models.infer_signature(
                    example.numpy(), model(example).detach().numpy()
                )
            mlflow.pytorch.log_model(
                model,
                name="model",
                signature=signature,
                input_example=example.numpy(),
                registered_model_name=os.environ["MLFLOW_MODEL_NAME"],
                serialization_format="pickle",
            )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pet classifier with MLflow tracking")
    parser.add_argument("--model", default="mobilenet_v2", choices=SUPPORTED_MODELS)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--register",
        action="store_true",
        help="also register the model in the MLflow model registry",
    )
    return parser.parse_args()


def main() -> None:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    args = parse_args()
    config = {
        "model": args.model,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "data_dir": args.data_dir,
        "num_workers": args.num_workers,
    }
    result = run_training(config, register=args.register)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
