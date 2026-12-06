"""REST API (FastAPI) of the MLOps project (Lab 3: ONNX Runtime serving)."""

from contextlib import asynccontextmanager
import io

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from mylib.imaging import PetClassifier, load_image_from_bytes, load_metadata, resize_image


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the ONNX classifier once at startup and store it in app.state."""
    application.state.classifier = PetClassifier()
    application.state.model_metadata = load_metadata()
    yield


app = FastAPI(
    title="MLOps Lab3 API - Pet Classifier",
    description="API of the MLOps project: Oxford-IIIT Pet classifier served with ONNX Runtime.",
    version="0.3.0",
    lifespan=lifespan,
)
templates = Jinja2Templates(directory="templates")


@app.get("/")
def home(request: Request):
    """Return the HTML home page of the API."""
    return templates.TemplateResponse(request=request, name="home.html")


@app.get("/health")
def health(request: Request):
    """Return service health and metadata of the champion model in production."""
    metadata = getattr(request.app.state, "model_metadata", {})
    return {
        "status": "ok",
        "model_name": metadata.get("model_name"),
        "version": metadata.get("version"),
        "run_id": metadata.get("run_id"),
        "val_accuracy": metadata.get("val_accuracy"),
        "test_accuracy": metadata.get("test_accuracy"),
    }


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """Predict the pet breed of the uploaded image using the ONNX model."""
    try:
        image = load_image_from_bytes(await _read_image(file))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    predicted_class = await run_in_threadpool(request.app.state.classifier.predict, image)
    return {"predicted_class": predicted_class}


@app.post("/resize")
async def resize(file: UploadFile = File(...), width: int = Form(...), height: int = Form(...)):
    """Resize the uploaded image to the given width and height."""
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
