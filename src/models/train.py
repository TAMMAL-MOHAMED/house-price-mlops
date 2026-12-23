# src/models/train.py
"""
Model training module — with full MLflow experiment tracking (MLflow 3.x).

What we log to MLflow in this version:
  - Parameters : model type, hyperparameters, data config, random seeds
  - Metrics    : MAE, RMSE, R² on the test set
  - Artifacts  : the trained model (sklearn flavor), feature importance plot,
                 the params.yaml snapshot for exact reproducibility
  - Tags       : dataset info, pipeline stage metadata, validation status
  - Signature  : input/output schema so MLflow can validate inference requests
  - Model Registry: the model is registered and given the 'challenger' alias

Usage (standalone):
    python src/models/train.py
"""

import json
import logging
import tempfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe in Docker / CI
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ------- Logging ---------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("models.train")


# ------- Config -------
def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


# ------- Model factory -------
def get_model(params: dict):
    model_name = params["train"]["model"]
    random_state = params["train"]["random_state"]

    if model_name == "linear_regression":
        logger.info("Model: LinearRegression")
        return LinearRegression(), {}

    elif model_name == "random_forest":
        rf = params["train"]["random_forest"]
        logger.info(
            f"Model: RandomForestRegressor | "
            f"n_estimators={rf['n_estimators']} | "
            f"max_depth={rf['max_depth']}"
        )
        return RandomForestRegressor(
            n_estimators=rf["n_estimators"],
            max_depth=rf["max_depth"],
            min_samples_split=rf["min_samples_split"],
            random_state=random_state,
        ), rf

    else:
        raise ValueError(f"Unknown model type: '{model_name}'")


# ------- Evaluation -------
def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }
    logger.info(
        f"Test metrics → "
        f"MAE: ${metrics['mae']:,.0f} | "
        f"RMSE: ${metrics['rmse']:,.0f} | "
        f"R²: {metrics['r2']:.4f}"
    )
    return metrics


# ------- Artifact: feature importance plot -------
def plot_feature_importance(
    model, feature_names: list, output_path: str
) -> str | None:
    if not hasattr(model, "feature_importances_"):
        logger.info("Model has no feature_importances_ — skipping plot.")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals = importances[indices]

    fig, ax = plt.subplots(figsize=(10, max(4, len(feature_names) * 0.4)))
    ax.barh(sorted_names[::-1], sorted_vals[::-1], color="steelblue")
    ax.set_xlabel("Importance score")
    ax.set_title("Feature Importances (RandomForest)")
    ax.axvline(x=0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Feature importance plot saved → {output_path}")
    return output_path


# ------- Metrics: save JSON for DVC -------
def save_metrics(metrics: dict, output_path: str = "metrics.json") -> None:
    with open(output_path, "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)
    logger.info(f"Metrics saved → {output_path}")


# ------- MLflow: full experiment run -------
def run_mlflow_experiment(
    model,
    model_hparams: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    metrics: dict,
    params: dict,
) -> str:
    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_name"]
    model_type = params["train"]["model"]

    mlflow.set_tracking_uri(tracking_uri)

    # Automatically restore the experiment if it was soft-deleted in the UI
    client = MlflowClient(tracking_uri=tracking_uri)
    existing_exp = client.get_experiment_by_name(experiment_name)
    if existing_exp and existing_exp.lifecycle_stage == "deleted":
        logger.warning(f"Experiment '{experiment_name}' was deleted — restoring it.")
        client.restore_experiment(existing_exp.experiment_id)

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{model_type}_run_v1") as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run started | experiment='{experiment_name}' | run_id={run_id}")

        # ------- 1. Log parameters -------
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("test_size", params["data"]["test_size"])
        mlflow.log_param("random_state", params["train"]["random_state"])
        mlflow.log_param("n_train_rows", len(X_train))
        mlflow.log_param("n_test_rows", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])

        for k, v in model_hparams.items():
            mlflow.log_param(k, v)

        # ------- 2. Log metrics -------
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # ------- 3. Log tags -------
        mlflow.set_tag("pipeline_stage", "train")
        mlflow.set_tag("dataset_rows", str(len(X_train) + len(X_test)))
        mlflow.set_tag("feature_columns", str(list(X_train.columns)))

        # ------- 4. Log model with signature -------
        signature = infer_signature(
            model_input=X_train,
            model_output=model.predict(X_train),
        )
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            registered_model_name=experiment_name,
            input_example=X_train.iloc[:3],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        logger.info("Model logged with signature and input example.")

        # ------- 5. Log feature importance plot (cross-platform temp dir) -------
        with tempfile.TemporaryDirectory() as tmpdir:
            plot_file = str(Path(tmpdir) / "feature_importance.png")
            plot_path = plot_feature_importance(
                model,
                list(X_train.columns),
                output_path=plot_file,
            )
            if plot_path:
                mlflow.log_artifact(plot_path, artifact_path="plots")

        # ------- 6. Log the params.yaml snapshot -------
        mlflow.log_artifact("params.yaml", artifact_path="config")

        logger.info(
            f"Run complete. View at: "
            f"{tracking_uri}/#/experiments/{run.info.experiment_id}"
            f"/runs/{run_id}"
        )

    return run_id


# ------- Model Registry: register as a 'challenger' candidate -------
def register_as_challenger(run_id: str, params: dict) -> str:
    """
    Register the model version produced by this run and mark it as the
    'challenger' — a candidate waiting to be compared against whatever
    is currently the 'champion' (the model actually serving predictions).

    This replaces the deprecated stage-based promotion
    (`transition_model_version_stage(stage="Staging")`), which MLflow
    began deprecating in 2.9 in favor of aliases + tags. Aliases are
    mutable pointers — unique per model name — so there is never any
    ambiguity about which version 'challenger' or 'champion' means,
    even if ten people train ten models today.

    This function only ASSIGNS the alias. It does NOT decide whether this
    challenger is actually good enough to become champion — that decision
    is made separately, by comparing metrics (see the CI/CD evaluation
    gate in Chapter 9), so a bad run can never silently become champion
    just because it finished training.
    """
    tracking_uri = params["mlflow"]["tracking_uri"]
    model_name = params["mlflow"]["experiment_name"]

    client = MlflowClient(tracking_uri=tracking_uri)

    # Filter by run_id (not just name) so concurrent/rapid runs can never
    # cause us to grab the wrong version — only the version WE just
    # produced in THIS run qualifies.
    versions = client.search_model_versions(
        f"name='{model_name}' and run_id='{run_id}'"
    )
    latest = sorted(versions, key=lambda v: int(v.version))[-1]

    logger.info(
        f"Registered model '{model_name}' | version={latest.version}"
    )

    # Assign the 'challenger' alias — a mutable pointer, not a fixed stage.
    client.set_registered_model_alias(
        name=model_name,
        alias="challenger",
        version=latest.version,
    )

    # Record audit/governance metadata as a tag, separate from the alias.
    # The alias answers "which version do I load for X purpose?"
    # The tag answers "what do we know about this version's quality?"
    client.set_model_version_tag(
        name=model_name,
        version=latest.version,
        key="validation_status",
        value="pending_gate",
    )

    logger.info(
        f"Model v{latest.version} tagged '@challenger' "
        f"(validation_status=pending_gate). "
        f"View registry at: {tracking_uri}/#/models/{model_name}"
    )

    return latest.version


# ------- Pipeline entry point -------
def main():
    params = load_params()

    features_path = params["data"]["features_path"]
    model_artifact_path = params["model"]["artifact_path"]
    target_col = params["features"]["target"]

    Path(model_artifact_path).parent.mkdir(parents=True, exist_ok=True)

    # ------- Load data -------
    logger.info(f"Loading features from {features_path}")
    df = pd.read_csv(features_path)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ------- Split -------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["data"]["test_size"],
        random_state=params["train"]["random_state"],
    )
    logger.info(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # ------- Train -------
    model, hparams = get_model(params)
    model.fit(X_train, y_train)
    logger.info("Training complete.")

    # ------- Evaluate -------
    metrics = evaluate(model, X_test, y_test)

    # ------- Log to MLflow -------
    run_id = run_mlflow_experiment(
        model=model,
        model_hparams=hparams,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metrics=metrics,
        params=params,
    )

    # ------- Register as a challenger candidate -------
    register_as_challenger(run_id, params)

    # ------- Save locally for DVC + API -------
    joblib.dump(model, model_artifact_path)
    logger.info(f"Model artifact saved → {model_artifact_path}")

    # ------- Save metrics for DVC -------
    save_metrics(metrics)
    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    main()
