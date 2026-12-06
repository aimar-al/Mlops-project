"""Hyperparameter search for Lab 3 with Optuna (TPE sampler + MedianPruner).

The search runs inside an MLflow parent run ("optuna-hpo"); every trial is
a nested child run created by train.run_training, so the MLflow UI shows
the full hierarchy. Each trial reports its validation accuracy after every
epoch, which lets the MedianPruner stop unpromising trials early.

Usage:
  uv run --env-file .env python -m train.search --n-trials 10 --epochs 3
"""

import argparse
import json
import os

import mlflow
import optuna

from train.train import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3, help="epochs per trial")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    args = parse_args()

    def objective(trial: optuna.Trial) -> float:
        config = {
            "model": trial.suggest_categorical("model", ["mobilenet_v2", "resnet18"]),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "epochs": args.epochs,
            "seed": args.seed,
            "data_dir": args.data_dir,
            "num_workers": args.num_workers,
        }
        result = run_training(config, nested=True, trial=trial)
        return result["val_accuracy"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )

    with mlflow.start_run(run_name="optuna-hpo") as parent_run:
        study.set_user_attr("mlflow_parent_run_id", parent_run.info.run_id)
        study.optimize(objective, n_trials=args.n_trials)

        best = study.best_trial
        mlflow.log_params(
            {
                "search": "Optuna TPE",
                "pruner": "MedianPruner(n_startup_trials=3, n_warmup_steps=1)",
                "n_trials": args.n_trials,
                "epochs_per_trial": args.epochs,
                "direction": "maximize val_accuracy",
            }
        )
        mlflow.log_metrics({"best_val_accuracy": best.value})
        mlflow.log_dict(
            {
                "trial_number": best.number,
                "params": best.params,
                "val_accuracy": best.value,
                "n_trials": len(study.trials),
                "n_pruned": len(
                    [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
                ),
            },
            "best_params.json",
        )

    summary = {
        "best_trial": best.number,
        "best_params": best.params,
        "best_val_accuracy": best.value,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
