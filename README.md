# MLOps Project (Lab 3)

[![CICD](https://github.com/aimar-al/Mlops-project/actions/workflows/CICD.yml/badge.svg)](https://github.com/aimar-al/Mlops-project/actions/workflows/CICD.yml)

Project of the **MLOps** course (Master's Degree in Machine Learning).
This repository covers Labs 1, 2 and 3 (tagged as `lab1`, `lab2` and `lab3`).
In Lab 3, the random placeholder classifier is replaced by a deep learning
model trained with **PyTorch** (transfer learning on the **Oxford-IIIT Pet**
dataset, 37 classes), tracked and versioned with **MLflow** on
**Databricks**, tuned with **Optuna**, exported to **ONNX**, and served
on CPU with **ONNX Runtime** inside a Docker container on **Render**.

The project is organized around five components:

- **Training & Registry** (`train/`): transfer learning pipeline with
  `MobileNetV2` and `ResNet18` (ImageNet normalization embedded as the
  first layer of the model to avoid train-serving skew), Optuna
  hyperparameter search (`TPESampler` + `MedianPruner`), MLflow tracking
  and Unity Catalog model registration, test evaluation and ONNX export.
- **Artifacts** (`artifacts/`): the promoted champion model serialized as a
  single ONNX file (`model.onnx`), the ordered class names (`labels.json`)
  and the model metadata (`metadata.json`), committed so production runs
  without PyTorch or MLflow.
- **Logic** (`mylib/`): image processing functions (loading from path or
  bytes, resizing, grayscale conversion) and the `PetClassifier` wrapper
  using `onnxruntime.InferenceSession`.
- **CLI** (`cli/`): command line interface (`click`) with `predict`,
  `resize`, `grayscale` and `classes` commands.
- **API & GUI** (`api/`, `gui/`): a **FastAPI** service that loads the
  ONNX classifier once at startup via `lifespan` and runs predictions in a
  threadpool, paired with an independent **Gradio** frontend hosted on
  Render (`https://mlops-gui.onrender.com/`).

All components are formatted with **black**, checked with **pylint**
(10.00/10), and tested with **pytest** (100% coverage across `api`, `cli`
and `mylib`). Common tasks are automated in the **Makefile**.

## Project structure

```text
Mlops-project/
├── .github/workflows/CICD.yml # CI/CD pipeline (GitHub Actions)
├── api/
│   ├── __init__.py
│   └── api.py                 # REST API (FastAPI + ONNX Runtime lifespan)
├── artifacts/
│   ├── labels.json            # 37 Oxford-IIIT Pet class names
│   ├── metadata.json          # Champion version, run_id, params and metrics
│   └── model.onnx             # Exported ONNX model (opset 18)
├── cli/
│   ├── __init__.py
│   └── cli.py                 # CLI (click)
├── gui/
│   ├── __init__.py
│   ├── app.py                 # Gradio frontend
│   └── requirements.txt       # Frontend dependencies (gradio, requests)
├── mylib/
│   ├── __init__.py
│   └── imaging.py             # Image processing and PetClassifier (ONNX)
├── templates/
│   └── home.html              # Home page of the API
├── tests/
│   ├── conftest.py            # Shared fixtures and image helper
│   ├── test_logic.py
│   ├── test_cli.py
│   ├── test_api.py
│   └── test_gui.py
├── train/
│   ├── __init__.py
│   ├── dataset.py             # Oxford-IIIT Pet 80/20 trainval split
│   ├── model.py               # ImageNetNormalize + frozen backbone + head
│   ├── train.py               # Training loop with MLflow tracking
│   ├── search.py              # Optuna HPO with nested MLflow runs
│   ├── promote.py             # Best model selection, test eval & ONNX export
│   └── smoke_mlflow.py        # Databricks MLflow connectivity check
├── .dockerignore
├── .env.example               # Template for MLflow environment variables
├── .pylintrc                  # Pylint rules (ignores optional train libs)
├── Dockerfile                 # Multi-stage build of the API container
├── Makefile                   # install, sync-train, lint, format, test...
├── pyproject.toml             # Runtime, dev and train dependency groups
└── .python-version            # Fixed Python version (3.13)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) as package and
environment manager. Training dependencies (`torch`, `torchvision`,
`mlflow`, `optuna`, `onnx`, `onnxscript`) are isolated in the `train`
dependency group so CI and the Docker runtime image only install
`onnxruntime`:

```bash
make install        # uv sync --locked (runtime + dev dependencies)
make sync-train     # uv sync --group train (adds training libraries)
```

To run training or model promotion scripts, copy `.env.example` to `.env`
and set `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME`
and your Databricks credentials (`.env` is gitignored).

## Usage

### Training, Hyperparameter Search & Promotion

```bash
# Single training run (add --register to log to the MLflow Model Registry)
uv run --env-file .env python -m train.train --model resnet18 --lr 0.0016 --batch-size 64 --epochs 15 --register

# Hyperparameter search with Optuna (TPE sampler + MedianPruner)
uv run --env-file .env python -m train.search --n-trials 10 --epochs 3

# Select best registered model, evaluate on official test set, export ONNX and set 'champion' alias
uv run --env-file .env python -m train.promote
```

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

Open http://localhost:8000 in the browser (interactive docs at
http://localhost:8000/docs). The endpoints are:

| Endpoint  | Method | Description                                                        |
|-----------|--------|--------------------------------------------------------------------|
| `/`       | GET    | HTML home page (`templates/home.html`)                             |
| `/health` | GET    | Service status and champion model metadata (`version`, accuracies) |
| `/predict`| POST   | Pet breed predicted by the ONNX model for the uploaded image       |
| `/resize` | POST   | Uploaded image resized to `width` x `height`                       |

### GUI (frontend)

```bash
make run-gui        # API_URL=http://localhost:8000 uv run python gui/app.py
```

Open http://localhost:7860, upload an image and press Submit.

## Containerization & Deployment (Render)

The `Dockerfile` uses a multi-stage build (`python:3.13-slim`):

- **Builder**: installs `uv` and runs `uv sync --frozen --no-dev --no-install-project`,
  installing only runtime dependencies (`onnxruntime`, `fastapi`, etc.,
  without PyTorch).
- **Runtime**: copies `/app/.venv`, `api`, `artifacts`, `mylib` and
  `templates`, runs as a non-root user (`appuser`), exposes `${PORT}` and defines a `HEALTHCHECK` on `/health`.  Both services run on [Render](https://render.com) (free CPU instances):  - **Backend (API)**: deployed from Docker Hub (`latest` tag) and redeployed via Deploy Hook from GitHub Actions. - **Frontend (GUI)**: deployed from the `gui/` folder at https://mlops-gui.onrender.com/ (calls the API via `API_URL` with a 90 s timeout to handle Render cold starts).  ## CI/CD pipeline  The workflow (`.github/workflows/CICD.yml`) runs on every push and pull request:  1. **build**: installs locked runtime/dev dependencies, checks formatting (`black`), runs `pylint` and runs `pytest` requiring >= 90\% coverage. 2. **docker**: builds the production image, runs a container smoke test against `/health`, and on pushes to `main` pushes `latest` and `${{ github.sha }}` to Docker Hub.
3. **deploy-backend**: triggers the Render API Deploy Hook on pushes to `main`.
4. **deploy-gui**: triggers the Render GUI Deploy Hook on pushes to `main`.

Pull requests are checked, but never deployed.

## License

Distributed under the MIT License (see `LICENSE`).
