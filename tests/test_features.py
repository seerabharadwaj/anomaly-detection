import pytest
from features.engineer import FeatureEngineer

def test_warmup_returns_none():
    """Test that insufficient history returns None rather than raising an exception."""
    engineer = FeatureEngineer(window_size=10, lag=1)
    # Only 5 historical points, need 9 for a full window of 10
    history = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = engineer.compute_features(history, 6.0)
    assert result is None

def test_z_score_constant_series():
    """Test that a flat/constant signal yields a z-score of 0 (no division by zero)."""
    engineer = FeatureEngineer(window_size=10, lag=1)
    # Provide enough history for the window
    history = [5.0] * 9
    result = engineer.compute_features(history, 5.0)
    
    assert result is not None
    assert result['z_score'] == 0.0

def test_z_score_outlier_exceeds_3():
    """
    Test that an injected outlier yields a z-score greater than 3.
    Uses a larger window size because the max possible z-score is bounded by sqrt(N-1).
    """
    engineer = FeatureEngineer(window_size=60, lag=1)
    history = [10.0] * 59
    # The current value is a massive outlier compared to the constant history
    result = engineer.compute_features(history, 100.0)
    
    assert result is not None
    assert result['z_score'] > 3.0

def test_fft_peak_non_negative():
    """Test that the FFT peak output is always non-negative."""
    engineer = FeatureEngineer(window_size=10, lag=1)
    # Give a wave-like history that crosses zero
    history = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]
    result = engineer.compute_features(history, -10.0)
    
    assert result is not None
    assert result['fft_peak'] >= 0.0
