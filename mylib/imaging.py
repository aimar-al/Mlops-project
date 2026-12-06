"""Image processing and ONNX Runtime inference logic of the project (MLOps Lab 3)."""

import io
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "artifacts" / "model.onnx")
DEFAULT_LABELS_PATH = str(PROJECT_ROOT / "artifacts" / "labels.json")
DEFAULT_METADATA_PATH = str(PROJECT_ROOT / "artifacts" / "metadata.json")
IMAGE_SIZE = (224, 224)


def load_image_from_path(path: str) -> Image.Image:
    """Load the image stored in ``path`` as an RGB PIL image."""
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ValueError(f"Cannot open image file: {path}") from error


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Load an image from the raw bytes of a file as an RGB PIL image."""
    if not data:
        raise ValueError("The received file is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except OSError as error:
        raise ValueError("The received file is not a valid image") from error


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize ``image`` to the given ``width`` and ``height`` in pixels."""
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers")
    return image.resize((width, height))


def convert_to_grayscale(image: Image.Image) -> Image.Image:
    """Convert ``image`` to grayscale (single channel L mode)."""
    return image.convert("L")


def load_labels(path: str = DEFAULT_LABELS_PATH) -> list[str]:
    """Load the ordered list of class names from JSON."""
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def load_metadata(path: str = DEFAULT_METADATA_PATH) -> dict:
    """Load the exported model metadata from JSON if available."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


class PetClassifier:
    """Wrapper around an ONNX Runtime InferenceSession for Oxford-IIIT Pet."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        labels_path: str = DEFAULT_LABELS_PATH,
        intra_op_num_threads: int = 2,
    ) -> None:
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_num_threads
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.labels = load_labels(labels_path)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize to 224x224 RGB and scale to [0, 1] NCHW float32 (normalization is in ONNX)."""
        if image is None:
            raise ValueError("No image to classify")
        rgb_image = image.convert("RGB")
        resized = rgb_image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        chw = np.transpose(array, (2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def predict(self, image: Image.Image) -> str:
        """Predict the class label of ``image`` using the loaded ONNX session."""
        batch = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: batch})
        logits = outputs[0][0]
        predicted_index = int(np.argmax(logits))
        return self.labels[predicted_index]
