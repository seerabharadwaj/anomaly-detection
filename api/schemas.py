from pydantic import BaseModel, Field, ConfigDict
from typing import Dict, List
from datetime import datetime

class PredictRequest(BaseModel):
    """
    Schema for the /predict endpoint request.
    Strictly validates input per PRD Section 13.
    """
    timestamp: datetime = Field(..., description="ISO8601 formatted timestamp")
    value: float = Field(..., description="The value of the time-series at the given timestamp")

class PredictResponse(BaseModel):
    """
    Schema for the /predict endpoint response.
    Matches exact structure required by PRD Section 13.
    """
    model_config = ConfigDict(protected_namespaces=())
    ensemble_score: float = Field(..., description="Final weighted anomaly score")
    is_anomaly: bool = Field(..., description="Binary anomaly flag based on adaptive threshold")
    model_scores: Dict[str, float] = Field(..., description="Individual model score breakdown (isolation_forest, prophet, lstm_ae)")
    threshold: float = Field(..., description="Current adaptive threshold used for classification")

class HealthResponse(BaseModel):
    """
    Schema for the /health endpoint response.
    """
    status: str = Field("ok", description="Status of the API")
    models_loaded: List[str] = Field(..., description="List of models successfully loaded")
