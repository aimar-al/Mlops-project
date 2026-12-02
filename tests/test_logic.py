"""Unit tests of the image processing logic (mylib/imaging.py).

Every function of the logic is tested in isolation, including the error
cases (missing files, invalid images and invalid sizes). The image bytes
come from the shared fixture defined in conftest.py.
"""

import pytest
from PIL import Image

from mylib.imaging import (
    CLASS_NAMES,
    convert_to_grayscale,
    load_image_from_bytes,
    load_image_from_path,
    predict_class,
    resize_image,
)
from tests.conftest import make_image_bytes


@pytest.fixture
def image_file(tmp_path, image_bytes):
    """Provide the path of a small image written to a temporary folder."""
    path = tmp_path / "perro.jpg"
    path.write_bytes(image_bytes)
    return str(path)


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


def test_predict_class_returns_valid_class(image_file):
    """The predicted class is always one of the defined class names."""
    image = load_image_from_path(image_file)
    assert predict_class(image) in CLASS_NAMES


def test_predict_class_reproducible_with_seed(image_file):
    """The same seed always produces the same predicted class."""
    image = load_image_from_path(image_file)
    assert predict_class(image, seed=7) == predict_class(image, seed=7)


def test_predict_class_without_image():
    """Predicting without an image raises ValueError."""
    with pytest.raises(ValueError):
        predict_class(None)
