"""Unit tests of the image processing and ONNX inference logic (mylib/imaging.py)."""

import os

import numpy as np
import pytest
from PIL import Image

from mylib.imaging import (
    DEFAULT_LABELS_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    PetClassifier,
    convert_to_grayscale,
    load_image_from_bytes,
    load_image_from_path,
    load_labels,
    load_metadata,
    resize_image,
)


@pytest.fixture
def image_file(tmp_path, image_bytes):
    """Provide the path of a small image written to a temporary folder."""
    path = tmp_path / "perro.jpg"
    path.write_bytes(image_bytes)
    return str(path)


def test_exported_artifacts_exist():
    """The serialized ONNX model, labels and metadata must exist before containerization."""
    assert os.path.isfile(DEFAULT_MODEL_PATH)
    assert os.path.isfile(DEFAULT_LABELS_PATH)
    assert os.path.isfile(DEFAULT_METADATA_PATH)


def test_load_labels_and_metadata():
    """The labels list has 37 pet classes and metadata describes the champion version."""
    labels = load_labels()
    assert len(labels) == 37
    metadata = load_metadata()
    assert metadata["num_classes"] == 37
    assert load_metadata("non_existent_metadata.json") == {}


def test_load_image_from_path(image_file):
    """A stored image is loaded as an RGB image with its original size."""
    image = load_image_from_path(image_file)
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (60, 40)


def test_load_image_from_path_missing(tmp_path):
    """A missing path raises FileNotFoundError."""
    missing = str(tmp_path / "nope.jpg")
    with pytest.raises(FileNotFoundError):
        load_image_from_path(missing)


def test_load_image_from_path_invalid(tmp_path):
    """A file that is not an image raises ValueError."""
    path = tmp_path / "fake.jpg"
    path.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        load_image_from_path(str(path))


@pytest.mark.parametrize("data", [b"", b"not an image at all"])
def test_load_image_from_bytes_invalid(data):
    """Empty or non image bytes raise ValueError."""
    with pytest.raises(ValueError):
        load_image_from_bytes(data)


def test_load_image_from_bytes(image_bytes):
    """The raw bytes of an image are decoded as an RGB image."""
    image = load_image_from_bytes(image_bytes)
    assert image.mode == "RGB"
    assert image.size == (60, 40)


@pytest.mark.parametrize(("width", "height"), [(30, 20), (1, 1), (100, 120)])
def test_resize_image_sizes(image_file, width, height):
    """The resized image has exactly the requested width and height."""
    image = load_image_from_path(image_file)
    resized = resize_image(image, width, height)
    assert resized.size == (width, height)


@pytest.mark.parametrize(("width", "height"), [(0, 10), (10, 0), (-5, 20)])
def test_resize_image_invalid_sizes(image_file, width, height):
    """Non positive sizes raise ValueError."""
    image = load_image_from_path(image_file)
    with pytest.raises(ValueError):
        resize_image(image, width, height)


def test_convert_to_grayscale(image_file):
    """The grayscale image has a single channel (mode L)."""
    image = load_image_from_path(image_file)
    gray = convert_to_grayscale(image)
    assert gray.mode == "L"


def test_classifier_preprocess_and_predict(image_file):
    """Preprocess produces a (1, 3, 224, 224) [0, 1] tensor and predict returns a valid breed."""
    image = load_image_from_path(image_file)
    classifier = PetClassifier()
    batch = classifier.preprocess(image)
    assert batch.shape == (1, 3, 224, 224)
    assert batch.dtype == np.float32
    assert 0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0
    assert classifier.predict(image) in load_labels()


def test_classifier_without_image():
    """Predicting without an image raises ValueError."""
    classifier = PetClassifier()
    with pytest.raises(ValueError):
        classifier.predict(None)
