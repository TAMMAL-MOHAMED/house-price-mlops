# src/models/train.py
"""
Model training module.

Responsibility: Train a model on the prepared features, evaluate it,
log everything to MLflow, and save the model artifact locally.

This script is the boundary between Data Science and ML Engineering.
The Data Science part is: choosing an algorithm and evaluating metrics.
The ML Engineering part is: MLflow logging, model registry, artifact saving.

Usage (standalone):
    python src/models/train.py
"""

import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("models.train")


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


# ── Model factory ─────────────────────────────────────────────────────────────
def get_model(params: dict):
    """
    Instantiate a model from the params.yaml configuration.

    The factory pattern here means adding a new algorithm only requires:
    1. Adding it to params.yaml
    2. Adding one elif branch here
    No other code changes needed. This is the Open/Closed principle applied
    to ML pipelines.
    """
    model_name = params["train"]["model"]
    random_state = params["train"]["random_state"]

    if model_name == "linear_regression":
        logger.info("Instantiating: LinearRegression")
        return LinearRegression()

    elif model_name == "random_forest":
        rf_params = params["train"]["random_forest"]
        logger.info(
            f"Instantiating: RandomForestRegressor "
            f"(n_estimators={rf_params['n_estimators']}, "
            f"max_depth={rf_params['max_depth']})"
        )
        return RandomForestRegressor(
            n_estimators=rf_params["n_estimators"],
            max_depth=rf_params["max_depth"],
            min_samples_split=rf_params["min_samples_split"],
            random_state=random_state,
        )

    else:
        raise ValueError(
            f"Unknown model '{model_name}' in params.yaml. "
            f"Supported: 'linear_regression', 'random_forest'"
        )


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Compute regression metrics on the test set.

    MAE  — Mean Absolute Error: average dollar error. Easy to explain.
    RMSE — Root Mean Squared Error: penalizes large errors more than MAE.
    R²   — Coefficient of determination: proportion of variance explained
           by the model. 1.0 = perfect, 0.0 = no better than predicting
           the mean, negative = worse than predicting the mean.
    """
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    metrics = {"mae": mae, "rmse": rmse, "r2": r2}
    logger.info(
        f"Evaluation results → "
        f"MAE: ${mae:,.0f} | RMSE: ${rmse:,.0f} | R²: {r2:.4f}"
    )
    return metrics

def save_metrics(metrics: dict, output_path: str = "metrics.json") -> None:
    """
    Save evaluation metrics to a JSON file for DVC metrics tracking.

    Why a separate JSON file?
    DVC can read this file and show metric diffs between commits:
        dvc metrics diff HEAD~1
        > mae: 45230 → 42100 (-3130)
        > r2:  0.82  → 0.85  (+0.03)

    This gives you a Git-native way to compare model performance
    across experiments without opening the MLflow UI.
    """
    with open(output_path, "w") as f:
        json.dump(
            {k: round(float(v), 4) for k, v in metrics.items()},
            f,
            indent=2,
        )
    logger.info(f"Saved metrics → {output_path}")


# ── MLflow logging ────────────────────────────────────────────────────────────
def log_to_mlflow(
    model,
    params: dict,
    metrics: dict,
    model_artifact_path: str,
) -> str:
    """
    Log a training run to MLflow: parameters, metrics, and the model artifact.

    MLflow concepts used here:
    - Experiment: a named collection of related runs (e.g., all runs for
      this project). Set once, then all runs go into it automatically.
    - Run: a single training execution. Has a unique run_id.
    - Parameters: the knobs we set before training (hyperparameters).
      Logged with mlflow.log_param() — immutable after logging.
    - Metrics: the numbers we measure after training (MAE, R²).
      Logged with mlflow.log_metric() — can be logged at multiple steps.
    - Artifact: any file associated with the run (the model .pkl, plots,
      datasets). Logged with mlflow.log_artifact().
    - Model: a special artifact with a standard format that MLflow can
      serve, register, and load back automatically.

    Returns the run_id, which we use to register the model version.
    """
    experiment_name = params["model"]["experiment_name"]
    model_name = params["train"]["model"]

    # Set the experiment (creates it if it doesn't exist)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{model_name}_run") as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run started | run_id: {run_id}")

        # ── Log parameters ────────────────────────────────────────────────
        # Log the top-level config so we can reproduce this run exactly
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("test_size", params["data"]["test_size"])
        mlflow.log_param("random_state", params["train"]["random_state"])

        # Log model-specific hyperparameters
        if model_name == "random_forest":
            rf = params["train"]["random_forest"]
            mlflow.log_param("n_estimators", rf["n_estimators"])
            mlflow.log_param("max_depth", rf["max_depth"])
            mlflow.log_param("min_samples_split", rf["min_samples_split"])

        # ── Log metrics ───────────────────────────────────────────────────
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # ── Log the model ─────────────────────────────────────────────────
        # mlflow.sklearn.log_model() saves the model in MLflow's standard
        # sklearn flavor. This means MLflow can later serve it via REST API
        # without you writing any serving code.
        # name is the name of the subdirectory inside the run's
        # artifact store where the model files will live.
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=experiment_name,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        logger.info(f"Model logged to MLflow | name='model'")

    logger.info(f"MLflow run complete | run_id: {run_id}")
    return run_id


# ── Pipeline entry point ──────────────────────────────────────────────────────
def main():
    params = load_params()

    # Paths from config
    features_path = params["data"]["features_path"]
    model_artifact_path = params["model"]["artifact_path"]
    target_col = params["features"]["target"]

    # Ensure model output directory exists
    Path(model_artifact_path).parent.mkdir(parents=True, exist_ok=True)

    # ── Load features ─────────────────────────────────────────────────────
    logger.info(f"Loading features from {features_path}")
    df = pd.read_csv(features_path)
    logger.info(f"Dataset shape: {df.shape}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ── Train/test split ──────────────────────────────────────────────────
    # random_state makes the split reproducible. The same random_state
    # always produces the same split, which is essential for fair model
    # comparison across experiments.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["data"]["test_size"],
        random_state=params["train"]["random_state"],
    )
    logger.info(
        f"Split: {len(X_train)} train rows | {len(X_test)} test rows"
    )

    # ── Train ─────────────────────────────────────────────────────────────
    model = get_model(params)
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training complete.")

    # ── Evaluate ──────────────────────────────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test)

    # ── Log to MLflow ─────────────────────────────────────────────────────
    # MLflow tracking URI defaults to a local ./mlruns directory.
    # In Chapter 8 we will point this to a proper MLflow server.
    log_to_mlflow(model, params, metrics, model_artifact_path)

    # ── Save model artifact locally ───────────────────────────────────────
    # We save a local copy in addition to the MLflow artifact store.
    # DVC will version this file. The inference API loads from this path.
    joblib.dump(model, model_artifact_path)
    logger.info(f"Saved model artifact → {model_artifact_path}")

    # Save metrics for DVC tracking
    save_metrics(metrics)
    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    main()