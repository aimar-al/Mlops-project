# Makefile of the MLOps project (Lab3)
# Usage: make
install:
	uv sync --locked
sync-train:
	uv sync --group train
lint:
	uv run python -m pylint --rcfile=.pylintrc api/*.py cli/*.py mylib/*.py train/*.py
format:
	uv run black api/*.py cli/*.py mylib/*.py tests/*.py train/*.py
format-check:
	uv run black --check api/*.py cli/*.py mylib/*.py tests/*.py train/*.py
test:
	uv run python -m pytest -v --cov=api --cov=cli --cov=mylib --cov-fail-under=90
refactor: format lint
all: install format-check lint test
run-api:
	uv run python -m api.api
run-gui:
	API_URL=http://localhost:8000 uv run python gui/app.py
.PHONY: install sync-train lint format format-check test refactor all run-api run-gui
