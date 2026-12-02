"""Integration tests of the API (api/api.py) with the fastapi TestClient.

The tests use a shared client fixture (TestClient), made like the
CliRunner fixture of the CLI tests. The image is sent as multipart/form-
data: the binary file in the files dictionary and the size parameters in
the data dictionary, as described in the lab guide.
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib.imaging import CLASS_NAMES


@pytest.fixture
def client() -> TestClient:
    """Provide a TestClient shared by all the API integration tests."""
    return TestClient(app)


def test_home(client):
    """The home endpoint returns the HTML page of the API."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "image classifier" in response.text


def test_health(client):
    """The health endpoint returns the health check response."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, image_bytes):
    """The predict endpoint returns one of the valid class names."""
    response = client.post(
        "/predict",
        files={"file": ("perro.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["predicted_class"] in CLASS_NAMES


def test_predict_empty_file(client):
    """An empty upload returns a 400 error."""
    response = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


def test_predict_invalid_image(client):
    """Bytes that are not an image return a 400 error."""
    response = client.post(
        "/predict",
        files={"file": ("fake.jpg", b"this is not an image", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_predict_missing_file(client):
    """A request without a file returns a 422 validation error."""
    response = client.post("/predict")
    assert response.status_code == 422


@pytest.mark.parametrize(("width", "height"), [(25, 15), (10, 10), (80, 40)])
def test_resize(client, image_bytes, width, height):
    """The resize endpoint returns the image with the requested size."""
    response = client.post(
        "/resize",
        files={"file": ("perro.jpg", image_bytes, "image/jpeg")},
        data={"width": str(width), "height": str(height)},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(response.content)) as resized:
        assert resized.size == (width, height)


def test_resize_invalid_size(client, image_bytes):
    """A non positive size returns a 400 error."""
    response = client.post(
        "/resize",
        files={"file": ("perro.jpg", image_bytes, "image/jpeg")},
        data={"width": "0", "height": "15"},
    )
    assert response.status_code == 400


def test_resize_non_numeric_width(client, image_bytes):
    """A non numeric width returns a 422 validation error."""
    response = client.post(
        "/resize",
        files={"file": ("perro.jpg", image_bytes, "image/jpeg")},
        data={"width": "abc", "height": "15"},
    )
    assert response.status_code == 422


def test_resize_missing_parameters(client, image_bytes):
    """Missing width or height returns a 422 validation error."""
    response = client.post(
        "/resize",
        files={"file": ("perro.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 422
