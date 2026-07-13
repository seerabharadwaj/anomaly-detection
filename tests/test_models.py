import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from models.isolation_forest import IFModel
from models.prophet_model import ProphetModel
from models.lstm_autoencoder import LSTMAETrainer

@pytest.fixture
def if_data():
    """Generates synthetic normal data and an explicit massive anomaly point for IF."""
    np.random.seed(42)
    # Normal data: 100 samples, 7 features, centered at 0
    X_normal = np.random.normal(0, 1, (100, 7))
    # Anomaly: massive structural deviation to guarantee mathematical separation in unit test
    X_anomaly = np.array([[100.0] * 7])
    return X_normal, X_anomaly

def test_isolation_forest(if_data):
    """Tests Isolation Forest fit, score shapes, and anomaly detection."""
    X_normal, X_anomaly = if_data
    model = IFModel(contamination=0.05, random_state=42)
    
    # Test fit
    model.fit(X_normal)
    assert model.is_fitted
    
    # Test batch score shapes/types
    scores_normal = model.score(X_normal)
    assert isinstance(scores_normal, np.ndarray)
    assert scores_normal.shape == (100,)
    
    # Test single point score shape/type
    score_single = model.score(X_normal[0:1])
    assert isinstance(score_single, float)
    
    # Sanity check: Anomaly must score higher than the mean of normal points
    score_anomaly = model.score(X_anomaly)
    assert score_anomaly > np.mean(scores_normal)

@pytest.fixture
def prophet_data():
    """Generates a synthetic sine wave time series and an explicit anomaly point."""
    np.random.seed(42)
    dates = [datetime(2026, 1, 1) + timedelta(days=i) for i in range(100)]
    y_normal = np.sin(np.linspace(0, 10, 100)) + np.random.normal(0, 0.1, 100)
    
    df_normal = pd.DataFrame({'ds': dates, 'y': y_normal})
    
    df_anomaly = pd.DataFrame({
        'ds': [datetime(2026, 1, 1) + timedelta(days=100)],
        'y': [100.0]  # Massive spike breaking the sine wave trend
    })
    
    return df_normal, df_anomaly

def test_prophet_model(prophet_data):
    """Tests Prophet fit, score shapes, and anomaly detection."""
    df_normal, df_anomaly = prophet_data
    
    try:
        model = ProphetModel(interval_width=0.99)
    except AttributeError as e:
        if 'stan_backend' in str(e):
            pytest.skip("Skipping Prophet test because Windows C++ build tools (cmdstan) are missing.")
        raise e
    
    # Test fit
    model.fit(df_normal)
    assert model.is_fitted
    
    # Test batch score shapes/types
    scores_normal = model.score(df_normal)
    assert isinstance(scores_normal, np.ndarray)
    assert scores_normal.shape == (100,)
    
    # Test single point score shape/type
    score_single = model.score(df_normal.iloc[[0]])
    assert isinstance(score_single, float)
    
    # Sanity check: Anomaly must score higher than normal
    score_anomaly = model.score(df_anomaly)
    assert score_anomaly > np.mean(scores_normal)

@pytest.fixture
def lstm_data():
    """Generates synthetic normal sequences and a sequence ending in a massive anomaly."""
    np.random.seed(42)
    import torch
    torch.manual_seed(42)
    
    # Normal data: 100 samples, 7 features
    X_normal = np.random.normal(0, 1, (100, 7))
    
    # Anomaly window: 59 normal points, 1 massive spike at the end
    X_anomaly = np.random.normal(0, 1, (60, 7))
    X_anomaly[-1] = [100.0] * 7
    return X_normal, X_anomaly

def test_lstm_autoencoder(lstm_data):
    """Tests PyTorch LSTM Autoencoder fit, score shapes, and anomaly detection."""
    X_normal, X_anomaly = lstm_data
    # Fast training for test: 2 epochs, tiny hidden dim
    model = LSTMAETrainer(n_features=7, seq_len=60, epochs=2, hidden_dim=4, batch_size=16)
    
    # Test fit
    model.fit(X_normal)
    assert model.is_fitted
    assert model.threshold is not None
    
    # Test batch score shapes/types
    scores_normal = model.score(X_normal)
    assert isinstance(scores_normal, np.ndarray)
    # Number of windows = len(X) - seq_len + 1 = 100 - 60 + 1 = 41
    assert scores_normal.shape == (41,)
    
    # Test single window score shape/type
    score_single = model.score(X_anomaly)
    assert isinstance(score_single, float)
    
    # Sanity check: Anomaly reconstruction error must be higher than average normal
    assert score_single > np.mean(scores_normal)

def test_ensemble_disagreement():
    """
    Explicitly tests the PRD Section 15 edge case: 
    Ensemble receiving disagreeing signals from all three models.
    """
    from models.ensemble import EnsembleScorer
    
    scorer = EnsembleScorer(if_weight=0.33, prophet_weight=0.33, lstm_weight=0.34)
    
    # Baseline normal scores
    s_if = 1.0
    s_pr = 1.0
    s_ls = 1.0
    
    # Scenario: Isolation Forest strongly flags (Score = 10.0), but Prophet and LSTM say normal (Score = 1.0)
    disagreement_score = scorer.score(if_scores=10.0, prophet_scores=s_pr, lstm_scores=s_ls)
    
    # TESTABLE RULE 1: The ensemble must drastically dampen the single extreme model.
    # Instead of firing a 10.0 alert, the weighted sum suppresses it to ~3.97
    assert disagreement_score < 4.0
    assert disagreement_score < 10.0  # Proves the single-model false positive is dampened
    
    # TESTABLE RULE 2: Consensus forces a higher score than disagreement
    consensus_score = scorer.score(if_scores=10.0, prophet_scores=10.0, lstm_scores=10.0)
    assert consensus_score == 10.0
    assert consensus_score > disagreement_score

