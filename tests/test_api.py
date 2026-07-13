import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
import numpy as np

# Mock the model load and score methods to avoid needing physical artifacts during testing
@pytest.fixture(autouse=True)
def mock_models():
    with patch("models.isolation_forest.IFModel.load"), \
         patch("models.prophet_model.ProphetModel.load"), \
         patch("models.lstm_autoencoder.LSTMAETrainer.load"), \
         patch("models.isolation_forest.IFModel.score", return_value=np.array([0.5])), \
         patch("models.prophet_model.ProphetModel.score", return_value=np.array([0.5])), \
         patch("models.lstm_autoencoder.LSTMAETrainer.score", return_value=np.array([0.5])):
        yield

from api.main import app

@pytest.fixture
def client(mock_models):
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    """
    Test /health returns 200 with models_loaded populated.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "isolation_forest" in data["models_loaded"]
    assert "prophet" in data["models_loaded"]
    assert "lstm_ae" in data["models_loaded"]

def test_predict_valid_request(client):
    """
    Test a valid /predict request returns 200 with the expected schema.
    """
    payload = {
        "timestamp": "2026-06-30T10:00:00Z",
        "value": 15.5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    # Check all four documented response fields
    assert "ensemble_score" in data
    assert "is_anomaly" in data
    assert "model_scores" in data
    assert "threshold" in data
    
    assert "isolation_forest" in data["model_scores"]
    assert "prophet" in data["model_scores"]
    assert "lstm_ae" in data["model_scores"]

def test_predict_malformed_request(client):
    """
    Test a malformed request returns 422.
    """
    # Missing timestamp
    payload = {
        "value": 15.5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    
    # Invalid timestamp
    payload = {
        "timestamp": "not-a-timestamp",
        "value": 15.5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
