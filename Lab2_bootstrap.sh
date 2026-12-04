#!/usr/bin/env bash
# Lab2 bootstrap: recreates the project files in the current directory.
# Usage: bash Lab2_bootstrap.sh   (run it inside the repository root, e.g. ~/Mlops-project)
set -euo pipefail
mkdir -p mylib cli api gui templates tests .github/workflows
# The CI workflow of Lab1 and the Modal files are replaced
rm -f .github/workflows/ci.yml modal_app.py gui_app.py

cat > .python-version <<'LAB2_EOF_9e4f'
3.13
LAB2_EOF_9e4f
echo "created: .python-version"

cat > .gitignore <<'LAB2_EOF_9e4f'
# Python
__pycache__/
*.py[cod]
.venv/
venv/

# Testing and coverage
.pytest_cache/
.coverage
coverage.xml
htmlcov/

# Editors
.vscode/
.idea/

# Note: uv.lock is committed on purpose (reproducible installs).
LAB2_EOF_9e4f
echo "created: .gitignore"

cat > .dockerignore <<'LAB2_EOF_9e4f'
# Files excluded from the Docker build context
.git
.github
.venv
venv
__pycache__
*.py[cod]
.pytest_cache
.coverage
htmlcov
tests
gui
cli
Makefile
README.md
LICENSE
.dockerignore
Dockerfile
.python-version
.gitignore
LAB2_EOF_9e4f
echo "created: .dockerignore"

cat > LICENSE <<'LAB2_EOF_9e4f'
MIT License

Copyright (c) 2026 aimar-al

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
LAB2_EOF_9e4f
echo "created: LICENSE"

cat > Makefile <<'LAB2_EOF_9e4f'
# Makefile of the MLOps project (Lab2)
# Usage: make <option-name>

install:
	uv sync --locked

lint:
	uv run python -m pylint api/*.py cli/*.py mylib/*.py

format:
	uv run black api/*.py cli/*.py mylib/*.py tests/*.py

format-check:
	uv run black --check api/*.py cli/*.py mylib/*.py tests/*.py

test:
	uv run python -m pytest -v --cov=api --cov=cli --cov=mylib --cov-fail-under=90

refactor: format lint

all: install format-check lint test

run-api:
	uv run python -m api.api

run-gui:
	API_URL=http://localhost:8000 uv run python gui/app.py

.PHONY: install lint format format-check test refactor all run-api run-gui
LAB2_EOF_9e4f
echo "created: Makefile"

cat > pyproject.toml <<'LAB2_EOF_9e4f'
[project]
name = "mlops-project"
version = "0.1.0"
description = "MLOps course project (Labs 1-3): image classification tool with logic, CLI and FastAPI"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "click>=8.1",
    "fastapi>=0.115",
    "uvicorn>=0.30",
    "jinja2>=3.1",
    "python-multipart>=0.0.9",
    "pillow>=10.4",
]

[dependency-groups]
dev = [
    "black>=24.0",
    "pylint>=3.2",
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "httpx>=0.27",
    "gradio>=5.49.1,<6",
    "requests>=2.34.2",
]

[tool.uv]
package = false

[tool.black]
line-length = 100

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
LAB2_EOF_9e4f
echo "created: pyproject.toml"

cat > README.md <<'LAB2_EOF_9e4f'
# MLOps Project (Lab2)

[![CICD](https://github.com/aimar-al/Mlops-project/actions/workflows/CICD.yml/badge.svg)](https://github.com/aimar-al/Mlops-project/actions/workflows/CICD.yml)

Project of the **MLOps** course (Master's Degree in Machine Learning).
This second lab turns the image classification tool of Lab1 into a
deployed application: the API is containerized with Docker, published to
Docker Hub and hosted on **Render** together with a Gradio frontend
(GUI).

The project is organized around four components:

- **Logic** (`mylib/`): a reusable library with the image processing
  functions — loading images (from a path or from raw bytes), resizing,
  grayscale conversion and the class prediction (random, as a placeholder
  for the deep learning model of Lab3).
- **CLI** (`cli/`): a command line interface (click) to interact with the
  logic: `predict`, `resize`, `grayscale` and `classes` commands.
- **API** (`api/`): a REST API (FastAPI) that exposes the logic as a
  microservice: HTML home page, `/health` health check, `/predict` and
  `/resize` endpoints with multipart/form-data uploads.
- **GUI** (`gui/`): a Gradio frontend, an independent service that calls
  the `/predict` endpoint of the API over HTTP (the URL of the API is
  read from the `API_URL` environment variable, with a generous timeout
  because the API may be cold starting).

All the components are tested with **pytest** (unit tests of the logic,
integration tests of the CLI with `CliRunner`, of the API with the
`TestClient` of `fastapi.testclient`, and of the GUI with a mocked HTTP
call), formatted with **black**, and checked with **pylint**. The common
tasks are automated in a **Makefile**.

## Project structure

```
Mlops-project/
├── .github/workflows/CICD.yml # CI/CD pipeline (GitHub Actions)
├── api/
│   ├── __init__.py
│   └── api.py                 # REST API (FastAPI)
├── cli/
│   ├── __init__.py
│   └── cli.py                 # CLI (click)
├── gui/
│   ├── __init__.py
│   ├── app.py                 # Gradio frontend
│   └── requirements.txt       # its only dependencies: gradio and requests
├── mylib/
│   ├── __init__.py
│   └── imaging.py             # logic of the application
├── templates/
│   └── home.html              # home page of the API
├── tests/
│   ├── conftest.py            # shared fixtures and image helper
│   ├── test_logic.py
│   ├── test_cli.py
│   ├── test_api.py
│   └── test_gui.py
├── .dockerignore
├── Dockerfile                 # multi-stage build of the API container
├── Makefile                   # install, lint, format, test... tasks
├── pyproject.toml             # dependencies (versions pinned in uv.lock)
└── .python-version            # fixed Python version (3.13)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) as package and
environment manager:

```bash
make install        # equivalent to: uv sync --locked
```

Runtime dependencies: click, fastapi, uvicorn, jinja2, python-multipart
and pillow. Development dependencies (added with `uv add --dev`): pylint,
pytest, pytest-cov, black, httpx, gradio and requests.

## Usage

### CLI

```bash
uv run python -m cli.cli --help
uv run python -m cli.cli classes
uv run python -m cli.cli predict perro.jpg
uv run python -m cli.cli resize perro.jpg --width 50 --height 50 --output small.jpg
uv run python -m cli.cli grayscale perro.jpg --output gray.jpg
```

### API

```bash
make run-api        # uv run python -m api.api (automatic reload)
```

Then open http://localhost:8000 in the browser. The endpoints are:

| Endpoint         | Method | Description                                  |
|------------------|--------|-----------------------------------------------|
| `/`              | GET    | HTML home page (`templates/home.html`)        |
| `/health`        | GET    | Health check: `{"status": "ok"}`              |
| `/predict`       | POST   | Random class of the uploaded image            |
| `/resize`        | POST   | Uploaded image resized to `width` x `height`  |

The interactive documentation is at http://localhost:8000/docs.

### GUI (frontend)

```bash
make run-gui        # API_URL=http://localhost:8000 uv run python gui/app.py
```

Open http://localhost:7860, upload an image and press Submit: the output
text box shows the class predicted by the API.

## Containerization

The `Dockerfile` is a multi-stage build with two stages:

- **Builder** (`python:3.13-slim`): installs the `uv` tool and uses it to
  install only the runtime dependencies (not the dev ones) with the exact
  versions of `uv.lock`, in a virtual environment (`/app/.venv`). This is
  where dependency resolution and package compilation happen; keeping it
  separate avoids shipping build-time artifacts in the final image.
- **Runtime** (`python:3.13-slim`): starts from a clean base image and
  copies the installed dependencies and the application source code
  (`api`, `mylib` and `templates`), so the final image only contains what
  is necessary to run the app. It runs as a non-root user and starts
  `uvicorn` serving the FastAPI API on the port given by the `PORT`
  variable (8000 by default; Render provides it). It includes a
  `HEALTHCHECK` that calls the `/health` endpoint.

Manual publication to Docker Hub:

```bash
docker build -t mlops-project .
docker tag mlops-project <dockerhub-username>/mlops-project:latest
docker push <dockerhub-username>/mlops-project:latest
```

## Deployment (Render)

Both services run on [Render](https://render.com) (free instance type):

- **Backend (API)**: a web service created from the existing image
  `docker.io/<dockerhub-username>/mlops-project:latest` of Docker Hub.
  The container serves the FastAPI app on the port that Render provides
  in the `PORT` variable. Redeploys are triggered by the CI/CD pipeline
  through the **Deploy Hook** of the service (a POST makes Render pull
  the latest image).

- **Frontend (GUI)**: a second web service created from the GitHub
  repository (Git Provider option), with root directory `gui`, build
  command `pip install -r requirements.txt`, start command
  `python app.py`, and the environment variables `API_URL` (public URL of
  the API service) and `PYTHON_VERSION` (3.13). Its **Auto-Deploy is
  off**: the CI/CD pipeline deploys it through its Deploy Hook after the
  tests pass, so it always builds the `gui` folder of the last commit
  that passed them.

Note: free Render services sleep after ~15 minutes of inactivity and
need up to a minute to wake up; the first request of the GUI has a
generous timeout (90 s) to cover this cold start.

## CI/CD pipeline

The pipeline (`.github/workflows/CICD.yml`) runs on every push and pull
request, with four jobs executed in order:

1. **build**: installs the packages, checks the format, lints the code
   and tests it with minimum coverage.
2. **docker**: builds the image (reusing the cache of previous runs),
   runs a smoke test (it starts the container and checks `/health`) and,
   only on push to main, publishes the image to Docker Hub with two
   tags: `latest` and the commit SHA.
3. **deploy-backend**: only on push to main; a POST to the deploy hook of
   the API service on Render (which pulls the latest image).
4. **deploy-gui**: only on push to main; a POST to the deploy hook of the
   GUI service on Render (which builds the `gui` folder of the commit).

Pull requests are checked, but never deployed.

## License

Distributed under the MIT License (see `LICENSE`).
LAB2_EOF_9e4f
echo "created: README.md"

cat > Dockerfile <<'LAB2_EOF_9e4f'
# Multi-stage Dockerfile of the MLOps project (Lab2, Render variant).
# The dependencies are installed in a virtual environment (/app/.venv)
# with the exact versions of uv.lock, and the runtime stage ships only
# that environment plus the application source code (no build artifacts).

# ---------------------------------------------------------------------------
# Stage 1 (builder): installs the runtime dependencies from uv.lock
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

# Compile .pyc files at install time (faster start-up) and copy instead of
# hard-linking (the cache and the venv live in different layers)
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN pip install --no-cache-dir uv

WORKDIR /app

# Only the dependency files: this layer is cached while they do not change
COPY pyproject.toml uv.lock ./

# --frozen: use exactly the versions of uv.lock (the same ones tested in CI)
# --no-dev: skip the development group (pytest, pylint, black, gradio, ...)
# --no-install-project: install only the dependencies; the code is copied later
RUN uv sync --frozen --no-dev --no-install-project

# ---------------------------------------------------------------------------
# Stage 2 (runtime): only the virtual environment and the source code
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8000

WORKDIR /app

# Non-root user to run the application
RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /app/.venv /app/.venv
COPY api ./api
COPY mylib ./mylib
COPY templates ./templates

USER appuser
EXPOSE 8000

# Docker marks the container as unhealthy if /health does not answer
# (python is used because the slim image does not include curl)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'), timeout=4)" || exit 1

# Render provides the port in the PORT environment variable (8000 by default)
CMD ["sh", "-c", "exec uvicorn api.api:app --host 0.0.0.0 --port ${PORT}"]
LAB2_EOF_9e4f
echo "created: Dockerfile"

cat > .github/workflows/CICD.yml <<'LAB2_EOF_9e4f'
name: CICD

on: [push, pull_request]

jobs:
  # Job 1: format check, lint and tests (same checks as Lab1)
  build:
    runs-on: ubuntu-latest
    steps:
      - name: Check out the repository
        uses: actions/checkout@v4

      - name: Set up uv (with cache of the dependencies)
        uses: astral-sh/setup-uv@v5
        with:
          enable-cache: true

      - name: Install packages (fails if uv.lock is out of date)
        run: make install

      - name: Check format
        run: make format-check

      - name: Lint
        run: make lint

      - name: Test (with minimum coverage)
        run: make test

  # Job 2: build, check and publish the Docker image
  docker:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - name: Check out the repository
        uses: actions/checkout@v4

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Build the image (reusing the cache of previous runs)
        uses: docker/build-push-action@v6
        with:
          context: .
          load: true
          tags: mlops-project:smoke
          cache-from: type=gha
          cache-to: type=gha,mode=max

      - name: "Smoke test: start the container and check /health"
        run: |
          docker run -d --name smoke -p 8000:8000 mlops-project:smoke
          for i in $(seq 1 30); do
            if curl -sf http://localhost:8000/health > /dev/null; then
              echo "Health check passed"
              docker rm -f smoke
              exit 0
            fi
            sleep 2
          done
          echo "Health check failed"
          docker logs smoke
          docker rm -f smoke
          exit 1

      - name: Log in to Docker Hub (only on push to main)
        if: github.event_name == 'push' && github.ref == 'refs/heads/main'
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Push the image with tags latest and commit SHA (only on push to main)
        if: github.event_name == 'push' && github.ref == 'refs/heads/main'
        uses: docker/build-push-action@v6
        with:
          context: .
          push: true
          tags: |
            ${{ secrets.DOCKERHUB_USERNAME }}/mlops-project:latest
            ${{ secrets.DOCKERHUB_USERNAME }}/mlops-project:${{ github.sha }}
          cache-from: type=gha
          cache-to: type=gha,mode=max

  # Job 3: deploy the API (backend) on Render
  deploy-backend:
    needs: docker
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Trigger the deployment of the API (Render pulls the latest image)
        run: curl -fsS -X POST "${{ secrets.RENDER_DEPLOY_HOOK_URL }}"

  # Job 4: deploy the GUI (frontend) on Render (it builds the gui folder)
  deploy-gui:
    needs: deploy-backend
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Trigger the deployment of the GUI
        run: curl -fsS -X POST "${{ secrets.RENDER_GUI_DEPLOY_HOOK_URL }}"
LAB2_EOF_9e4f
echo "created: .github/workflows/CICD.yml"

cat > mylib/__init__.py <<'LAB2_EOF_9e4f'
"""Reusable image processing logic of the MLOps project."""
LAB2_EOF_9e4f
echo "created: mylib/__init__.py"

cat > mylib/imaging.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: mylib/imaging.py"

cat > cli/__init__.py <<'LAB2_EOF_9e4f'
"""Command line interface package of the MLOps project."""
LAB2_EOF_9e4f
echo "created: cli/__init__.py"

cat > cli/cli.py <<'LAB2_EOF_9e4f'
"""Command line interface (CLI) of the MLOps project.

The interface is built with Click and interacts with the image processing
logic: it can predict the class of an image, resize it or convert it to
grayscale. Run it from the project root, for example:

    uv run python -m cli.cli --help
    uv run python -m cli.cli predict perro.jpg
"""

import click

from mylib.imaging import (
    CLASS_NAMES,
    convert_to_grayscale,
    load_image_from_path,
    predict_class,
    resize_image,
)


@click.group()
def cli() -> None:
    """Image classification CLI: predict, resize and grayscale commands."""


@cli.command()
@click.argument("file", type=click.Path(exists=True))
def predict(file: str) -> None:
    """Predict (randomly) the class of the image in FILE.

    Example: uv run python -m cli.cli predict perro.jpg
    """
    image = load_image_from_path(file)
    click.echo(f"Predicted class: {predict_class(image)}")


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--width", type=int, required=True, help="Width of the resulting image.")
@click.option("--height", type=int, required=True, help="Height of the resulting image.")
@click.option("--output", required=True, help="Path where the resized image is saved.")
def resize(file: str, width: int, height: int, output: str) -> None:
    """Resize the image in FILE to the given --width and --height.

    Example: uv run python -m cli.cli resize perro.jpg --width 50 --height 50 --output small.jpg
    """
    image = load_image_from_path(file)
    try:
        resized = resize_image(image, width, height)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    resized.save(output)
    click.echo(f"Saved resized image to {output}")


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", required=True, help="Path where the grayscale image is saved.")
def grayscale(file: str, output: str) -> None:
    """Convert the image in FILE to grayscale.

    Example: uv run python -m cli.cli grayscale perro.jpg --output gray.jpg
    """
    image = load_image_from_path(file)
    convert_to_grayscale(image).save(output)
    click.echo(f"Saved grayscale image to {output}")


@cli.command()
def classes() -> None:
    """List the class names the predictor can choose from."""
    click.echo(", ".join(CLASS_NAMES))


if __name__ == "__main__":
    cli()  # pragma: no cover
LAB2_EOF_9e4f
echo "created: cli/cli.py"

cat > api/__init__.py <<'LAB2_EOF_9e4f'
"""API package of the MLOps project."""
LAB2_EOF_9e4f
echo "created: api/__init__.py"

cat > api/api.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: api/api.py"

cat > templates/home.html <<'LAB2_EOF_9e4f'
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>MLOps Lab1 API — Image Classifier</title>
    <style>
        body {
            font-family: Georgia, 'Times New Roman', serif;
            max-width: 42rem;
            margin: 0 auto;
            padding: clamp(1.5rem, 5vw, 3rem);
            line-height: 1.6;
            color: #1a1a1a;
        }
        h1 { font-size: clamp(1.6rem, 5vw, 2.4rem); margin-bottom: 0.3rem; }
        p.subtitle { color: #555; margin-top: 0; }
        a { color: #0d6efd; }
        ul { padding-left: 1.2rem; }
        li { margin-bottom: 0.4rem; }
        code {
            background: #f1f5f9;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <h1>Welcome to the API of the image classifier</h1>
    <p class="subtitle">MLOps course — Lab1: logic, CLI and REST API.</p>
    <p>
        This API classifies images (randomly, for this first lab) and resizes them.
        Test the endpoints of the application in the
        <a href="/docs">interactive documentation (/docs)</a>.
    </p>
    <ul>
        <li><strong>GET /</strong> — this home page.</li>
        <li><strong>GET /health</strong> — health check of the service.</li>
        <li><strong>POST /predict</strong> — upload an image and get its (random) class.</li>
        <li><strong>POST /resize</strong> — upload an image and resize it to a given width and height.</li>
    </ul>
    <p>Health check: <a href="/health">/health</a></p>
</body>
</html>
LAB2_EOF_9e4f
echo "created: templates/home.html"

cat > gui/__init__.py <<'LAB2_EOF_9e4f'
"""GUI (Gradio frontend) package of the MLOps project."""
LAB2_EOF_9e4f
echo "created: gui/__init__.py"

cat > gui/app.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: gui/app.py"

cat > gui/requirements.txt <<'LAB2_EOF_9e4f'
gradio>=6.0
requests>=2.32
LAB2_EOF_9e4f
echo "created: gui/requirements.txt"

cat > tests/conftest.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: tests/conftest.py"

cat > tests/test_logic.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: tests/test_logic.py"

cat > tests/test_cli.py <<'LAB2_EOF_9e4f'
"""Integration tests between the CLI and the logic (cli/cli.py).

The tests use a shared CliRunner fixture (sent as an input argument to
every test). The image files are created inside the isolated filesystem
of the runner from the JPEG bytes generated by the conftest helper.
"""

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.imaging import CLASS_NAMES
from tests.conftest import make_image_bytes


@pytest.fixture
def runner() -> CliRunner:
    """Provide a CliRunner shared by all the CLI integration tests."""
    return CliRunner()


@pytest.fixture
def image_path(runner):
    """Create a small image inside the isolated filesystem of the runner."""
    with runner.isolated_filesystem():
        with open("perro.jpg", "wb") as file:
            file.write(make_image_bytes())
        yield "perro.jpg"


def test_cli_help_lists_commands(runner):
    """The CLI documents its commands in the help."""
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("predict", "resize", "grayscale", "classes"):
        assert command in result.output


def test_predict(runner, image_path):
    """The predict command prints one of the valid class names."""
    result = runner.invoke(cli, ["predict", image_path])
    assert result.exit_code == 0
    assert result.output.startswith("Predicted class: ")
    predicted = result.output.strip().replace("Predicted class: ", "")
    assert predicted in CLASS_NAMES


def test_predict_missing_file(runner):
    """Predicting a non existing file exits with an error."""
    result = runner.invoke(cli, ["predict", "nope.jpg"])
    assert result.exit_code != 0


def test_resize(runner, image_path):
    """The resize command saves the image with the requested size."""
    result = runner.invoke(
        cli,
        ["resize", image_path, "--width", "25", "--height", "15", "--output", "small.jpg"],
    )
    assert result.exit_code == 0
    assert "Saved resized image to small.jpg" in result.output
    with Image.open("small.jpg") as resized:
        assert resized.size == (25, 15)


def test_resize_invalid_size(runner, image_path):
    """A non positive size exits with an error and saves nothing."""
    result = runner.invoke(
        cli,
        ["resize", image_path, "--width", "0", "--height", "15", "--output", "small.jpg"],
    )
    assert result.exit_code != 0
    assert "Error" in result.output


def test_resize_missing_file(runner):
    """Resizing a non existing file exits with an error."""
    result = runner.invoke(cli, ["resize", "nope.jpg", "--width", "5", "--height", "5"])
    assert result.exit_code != 0


def test_grayscale(runner, image_path):
    """The grayscale command saves a single channel image."""
    result = runner.invoke(cli, ["grayscale", image_path, "--output", "gray.jpg"])
    assert result.exit_code == 0
    assert "Saved grayscale image to gray.jpg" in result.output
    with Image.open("gray.jpg") as gray:
        assert gray.mode == "L"


def test_classes(runner):
    """The classes command lists all the class names."""
    result = runner.invoke(cli, ["classes"])
    assert result.exit_code == 0
    for name in CLASS_NAMES:
        assert name in result.output
LAB2_EOF_9e4f
echo "created: tests/test_cli.py"

cat > tests/test_api.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: tests/test_api.py"

cat > tests/test_gui.py <<'LAB2_EOF_9e4f'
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
LAB2_EOF_9e4f
echo "created: tests/test_gui.py"

echo ""
echo "Done. Next steps:"
echo "  uv sync"
echo "  make all"
