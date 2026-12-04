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
