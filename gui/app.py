"""Gradio frontend (GUI) of the MLOps project.

The GUI is an independent service (the frontend): it does not import the
logic of the project, it only calls the /predict endpoint of the REST API
through HTTP. The public URL of the API is read from the API_URL
environment variable, never written in the code. It is hosted on Render
as a web service of its own (see README.md).

Run it locally against the local API (in another terminal):

    make run-api
    API_URL=http://localhost:8000 uv run python gui/app.py
    (opens http://localhost:7860)
"""

import os

import gradio as gr
import requests

# Public URL of the API (set by the hosting platform or by the CI/CD job)
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Generous timeout: Render's free services sleep after ~15 min of inactivity
# and need up to a minute to wake up; the first request may have to wake the
# API up too
REQUEST_TIMEOUT = 90


def predict_class_from_file(filepath: str) -> str:
    """Send the image file to the API and return the predicted class label.

    :param filepath: local path of the uploaded image.
    :return: the label shown in the output text box of the interface.
    """
    filename = os.path.basename(filepath)
    with open(filepath, "rb") as image_file:
        data = image_file.read()
    try:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, data, "image/jpeg")},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        predicted = response.json()["predicted_class"]
        return f"Predicted class: {predicted}"
    except requests.RequestException as error:
        return f"Error calling the API: {error}"
    except (KeyError, ValueError):
        return "Error: unexpected response from the API"


def build_interface() -> gr.Blocks:
    """Build the Gradio interface: one input image, one output text box."""
    return gr.Interface(
        fn=predict_class_from_file,
        api_name="predict",
        inputs=gr.Image(type="filepath", label="Image"),
        outputs=gr.Textbox(label="Predicted class"),
        title="MLOps Lab2 - Image classifier",
        description=(
            "Upload an image and press Submit. The class is predicted by the API "
            "(a random model in this lab, a deep learning model in Lab3)."
        ),
    )


if __name__ == "__main__":
    # Listen on all the interfaces and on the port set by the platform
    build_interface().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
