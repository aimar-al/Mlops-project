"""Image processing logic of the project (MLOps Lab1).

The module contains the reusable functions of the application: loading
images (from a path or from raw bytes), resizing, grayscale conversion and
the class prediction. The prediction of this first lab is random: it
chooses one class name from a fixed set of classes.
"""

import io
import random

from PIL import Image

# Class names used by the prediction method of this first lab.
CLASS_NAMES = ("cat", "dog", "bird", "car", "plane")


def load_image_from_path(path: str) -> Image.Image:
    """Load the image stored in ``path`` as an RGB PIL image.

    :param path: path to the image file.
    :return: the loaded image converted to RGB.
    :raises FileNotFoundError: when the path does not exist.
    :raises ValueError: when the file cannot be read as an image.
    """
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ValueError(f"Cannot open image file: {path}") from error


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Load an image from the raw bytes of a file as an RGB PIL image.

    :param data: raw bytes of the image (for example an uploaded file).
    :return: the loaded image converted to RGB.
    :raises ValueError: when the bytes cannot be decoded as an image.
    """
    if not data:
        raise ValueError("The received file is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except OSError as error:
        raise ValueError("The received file is not a valid image") from error


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize ``image`` to the given ``width`` and ``height`` in pixels.

    :param image: image to resize.
    :param width: width of the resulting image (positive integer).
    :param height: height of the resulting image (positive integer).
    :return: the resized image.
    :raises ValueError: when the width or the height are not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers")
    return image.resize((width, height))


def convert_to_grayscale(image: Image.Image) -> Image.Image:
    """Convert ``image`` to grayscale (single channel L mode).

    :param image: image to convert.
    :return: the grayscale version of the image.
    """
    return image.convert("L")


def predict_class(image: Image.Image, seed: int | None = None) -> str:
    """Predict the class of ``image``.

    In this first lab the prediction is a placeholder: one class name is
    chosen at random from :data:`CLASS_NAMES`. When ``seed`` is given, the
    choice is reproducible, which makes the prediction easy to test.

    :param image: image to classify.
    :param seed: seed for a reproducible prediction (default ``None``).
    :return: the name of the predicted class.
    :raises ValueError: when no image is provided.
    """
    if image is None:
        raise ValueError("No image to classify")
    return random.Random(seed).choice(CLASS_NAMES)
