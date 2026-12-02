"""REST API (FastAPI) of the MLOps project.

The API exposes the image processing logic as a microservice: the home
page (HTML), a health check endpoint, a random prediction endpoint and a
resize endpoint. The image is uploaded as a binary file (multipart/form-
data) and the size parameters are sent as form fields.

Run it from the project root with: uv run python -m api.api (or make
run-api), and open http://localhost:8000 in the browser.
"""

import io

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates

from mylib.imaging import load_image_from_bytes, predict_class, resize_image

app = FastAPI(
    title="MLOps Lab1 API - Image Classifier",
    description="API of the first MLOps lab: random image classifier with resize.",
    version="0.1.0",
)
templates = Jinja2Templates(directory="templates")


@app.get("/")
def home(request: Request):
    """Return the HTML home page of the API."""
    return templates.TemplateResponse(request=request, name="home.html")


@app.get("/health")
def health():
    """Return the health check response used to monitor the service."""
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict (randomly) the class of the uploaded image.

    The image is received as a multipart/form-data binary file. When the
    file cannot be decoded as an image, a 400 error is returned.
    """
    try:
        image = load_image_from_bytes(await _read_image(file))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"predicted_class": predict_class(image)}


@app.post("/resize")
async def resize(file: UploadFile = File(...), width: int = Form(...), height: int = Form(...)):
    """Resize the uploaded image to the given width and height.

    The image is received as a multipart/form-data binary file and the
    size parameters as form fields. The response is the resized image in
    JPEG format. When the file cannot be decoded or the size is not
    valid, a 400 error is returned.
    """
    try:
        image = load_image_from_bytes(await _read_image(file))
        resized = resize_image(image, width, height)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG")
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


async def _read_image(file: UploadFile) -> bytes:
    """Read the uploaded file and raise 400 when it is missing or empty."""
    data = await file.read()
    if not data:
        raise ValueError("No image was uploaded")
    return data


if __name__ == "__main__":
    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)  # pragma: no cover
