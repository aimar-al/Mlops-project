"""Connectivity check for the remote MLflow tracking server (Databricks).

Run: uv run --env-file .env python train/smoke_mlflow.py
Creates a test experiment and logs a minimal run to it.
"""

import os

import mlflow

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
experiment = mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
with mlflow.start_run(run_name="connectivity-check") as run:
    mlflow.log_params({"purpose": "smoke test", "platform": "databricks"})
    mlflow.log_metrics({"ok": 1.0})
print("Tracking URI:", mlflow.get_tracking_uri())
print("Experiment:", experiment.name)
print("Run ID:", run.info.run_id)
print("Check the run in the Databricks UI: Workspace -> Users -> <you> -> lab3-smoke")
