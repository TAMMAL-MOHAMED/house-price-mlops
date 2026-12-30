from typing import Literal
from pydantic import BaseModel, Field


class HouseInput(BaseModel):
    sqft: float = Field(..., gt=0, examples=[1800])
    bedrooms: int = Field(..., ge=1, le=20, examples=[3])
    bathrooms: float = Field(..., gt=0, le=20, examples=[2.0])
    location: Literal["Urban", "Suburb", "Downtown", "Rural", "Waterfront"] = "Suburb"
    year_built: int = Field(..., ge=1800, le=2026, examples=[2005])
    condition: Literal["Fair", "Good", "Excellent"] = "Good"


class PredictionOutput(BaseModel):
    predicted_price: float
    model_source: str
    latency_ms: float


class BatchPredictionOutput(BaseModel):
    predictions: list[float]
    count: int
    model_source: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str
