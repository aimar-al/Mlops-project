"""Shared fixtures and helpers for the test suite.

The image bytes used by the tests are generated with PIL instead of
committing a binary image to the repository. The generation follows the
same steps the API client performs: create the image, convert it to RGB,
save it into an in-memory buffer as JPEG and return the buffer contents.
"""

import io

import pytest
from PIL import Image


def make_image_bytes(width: int = 60, height: int = 40) -> bytes:
    """Create the JPEG bytes of a small generated RGB image."""
    image = Image.new("RGB", (width, height), (120, 40, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer.getvalue()


@pytest.fixture
def image_bytes() -> bytes:
    """Provide the JPEG bytes of a small image shared by several tests."""
    return make_image_bytes()
