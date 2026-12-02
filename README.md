# MLOps Project (Lab1)

[![CI](https://github.com/aimar-al/Mlops-project/actions/workflows/ci.yml/badge.svg)](https://github.com/aimar-al/Mlops-project/actions/workflows/ci.yml)

Project of the **MLOps** course (Master's Degree in Machine Learning).
This first lab builds the base of an image classification tool that will
be completed in the next labs. It is organized around three components:

- **Logic** (`mylib/`): a reusable library with the image processing
  functions — loading images (from a path or from raw bytes), resizing,
  grayscale conversion and the class prediction (random, as a placeholder
  for the deep learning model of Lab3).
- **CLI** (`cli/`): a command line interface (click) to interact with the
  logic: `predict`, `resize`, `grayscale` and `classes` commands.
- **API** (`api/`): a REST API (FastAPI) that exposes the logic as a
  microservice: HTML home page, `/health` health check, `/predict` and
  `/resize` endpoints with multipart/form-data uploads.

The three components are tested with **pytest** (unit tests of the logic
and integration tests of the CLI with `CliRunner` and of the API with the
`TestClient` of `fastapi.testclient`), formatted with **black**, and
checked with **pylint**. The common tasks are automated in a **Makefile**
and run on every push by the CI pipeline of GitHub Actions.

## Project structure

```
Mlops-project/
├── .github/workflows/ci.yml   # CI pipeline (GitHub Actions)
├── api/
│   ├── __init__.py
│   └── api.py                 # REST API (FastAPI)
├── cli/
│   ├── __init__.py
│   └── cli.py                 # CLI (click)
├── mylib/
│   ├── __init__.py
│   └── imaging.py             # logic of the application
├── templates/
│   └── home.html              # home page of the API
├── tests/
│   ├── conftest.py            # shared fixtures and image helper
│   ├── test_logic.py
│   ├── test_cli.py
│   └── test_api.py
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
pytest, pytest-cov, black and httpx.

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
|------------------|--------|----------------------------------------------|
| `/`              | GET    | HTML home page (`templates/home.html`)        |
| `/health`        | GET    | Health check: `{"status": "ok"}`              |
| `/predict`       | POST   | Random class of the uploaded image            |
| `/resize`        | POST   | Uploaded image resized to `width` x `height`  |

The interactive documentation is at http://localhost:8000/docs.

## Quality checks (Makefile)

```bash
make install        # install the dependencies (uv sync --locked)
make lint           # pylint over api, cli and mylib
make format         # black formatting
make format-check   # check the format without modifying the code (CI option)
make test           # pytest with coverage (minimum 90%)
make refactor       # format + lint
make all            # install, format-check, lint and test (CI pipeline)
```

## CI pipeline

The pipeline (`.github/workflows/ci.yml`) runs on every push and pull
request. It checks out the repository, installs uv with cache, installs
the packages (`make install`, which fails if `uv.lock` is out of date),
checks the format, lints the code and tests it with minimum coverage.

## License

Distributed under the MIT License (see `LICENSE`).
