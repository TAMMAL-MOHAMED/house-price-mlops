import os
import time
from contextlib import asynccontextmanager

import joblib
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
import urllib.request
from api.schemas import (
    BatchPredictionOutput,
    HealthResponse,
    HouseInput,
    PredictionOutput,
)

state = {"model": None, "preprocessor": None, "source": "unloaded"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["preprocessor"] = joblib.load(
        os.getenv("PREPROCESSOR_PATH", "models/preprocessor.pkl")
    )
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        urllib.request.urlopen(f"{mlflow_uri}/health", timeout=2)
        mlflow.set_tracking_uri(mlflow_uri)
        state["model"] = mlflow.sklearn.load_model("models:/house-price-prediction-mlops@champion")
        state["source"] = "mlflow:@champion"
    except Exception:
        state["model"] = joblib.load("models/model.pkl")
        state["source"] = "local:model.pkl"
    yield


app = FastAPI(title="House Price Prediction API", lifespan=lifespan)


def _prepare_features(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df["house_age"] = pd.Timestamp.now().year - df["year_built"]
    return state["preprocessor"].transform(df)


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = state["model"] is not None
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_source=state["source"],
    )


@app.post("/predict", response_model=PredictionOutput)
def predict(house: HouseInput):
    start = time.perf_counter()
    X = _prepare_features([house.model_dump()])
    price = float(state["model"].predict(X)[0])
    return PredictionOutput(
        predicted_price=round(price, 2),
        model_source=state["source"],
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictionOutput)
def predict_batch(houses: list[HouseInput]):
    if len(houses) > 100:
        raise HTTPException(status_code=400, detail="Maximum batch size is 100.")
    X = _prepare_features([h.model_dump() for h in houses])
    preds = [round(float(p), 2) for p in state["model"].predict(X)]
    return BatchPredictionOutput(
        predictions=preds,
        count=len(preds),
        model_source=state["source"],
    )
