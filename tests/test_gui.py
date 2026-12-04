"""Tests of the Gradio frontend (gui/app.py) with a mocked API.

The GUI is a client of the API, so its tests mock the HTTP call with
monkeypatch instead of starting the API: they check the request it
sends and how it renders the response, including the error cases.
"""

import pytest
import requests
from gradio import Interface

from gui.app import build_interface, predict_class_from_file
from tests.conftest import make_image_bytes


class FakeResponse:
    """Minimal fake of a successful requests response."""

    status_code = 200

    def raise_for_status(self):
        """The response is OK, nothing to raise."""

    def json(self):
        """Return the body of the fake response."""
        return {"predicted_class": "dog"}


@pytest.fixture
def image_file(tmp_path):
    """Provide the path of a small image written to a temporary folder."""
    path = tmp_path / "perro.jpg"
    path.write_bytes(make_image_bytes())
    return str(path)


def test_predict_calls_api_and_returns_label(monkeypatch, image_file):
    """The GUI posts the image to /predict and shows the predicted class."""
    captured = {}

    def fake_post(url, files=None, timeout=None):
        captured["url"] = url
        captured["files"] = files
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    result = predict_class_from_file(image_file)
    assert result == "Predicted class: dog"
    assert captured["url"].endswith("/predict")
    assert captured["files"]["file"][0] == "perro.jpg"
    assert captured["timeout"] >= 60  # generous timeout for cold starts


def test_predict_api_connection_error(monkeypatch, image_file):
    """A connection error is shown as an error message, not an exception."""

    def fake_post(url, files=None, timeout=None):
        raise requests.ConnectionError("API is down")

    monkeypatch.setattr(requests, "post", fake_post)
    result = predict_class_from_file(image_file)
    assert result.startswith("Error calling the API:")


def test_predict_api_http_error(monkeypatch, image_file):
    """An HTTP error status is shown as an error message."""

    class FakeErrorResponse(FakeResponse):
        status_code = 500

        def raise_for_status(self):
            """Simulate the 500 error of requests."""
            raise requests.HTTPError("500 Server Error")

    monkeypatch.setattr(requests, "post", lambda url, files=None, timeout=None: FakeErrorResponse())
    result = predict_class_from_file(image_file)
    assert result.startswith("Error calling the API:")


def test_predict_unexpected_body(monkeypatch, image_file):
    """A response without the predicted_class key is handled."""

    class FakeBadResponse(FakeResponse):
        def json(self):
            """Return a body without the expected key."""
            return {"something": "else"}

    monkeypatch.setattr(requests, "post", lambda url, files=None, timeout=None: FakeBadResponse())
    result = predict_class_from_file(image_file)
    assert result == "Error: unexpected response from the API"


def test_build_interface():
    """The interface is a Gradio interface with image input and text output."""
    demo = build_interface()
    assert isinstance(demo, Interface)
    assert demo.fn is predict_class_from_file
    assert demo.input_components[0].type == "filepath"  # input: the image
    assert "Predicted" in demo.output_components[0].label  # output: the text box
