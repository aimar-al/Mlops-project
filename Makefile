# Makefile of the MLOps project (Lab1)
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

.PHONY: install lint format format-check test refactor all run-api
