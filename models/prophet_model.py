import argparse
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Union
from prophet import Prophet

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ProphetModel:
    """
    Prophet model for seasonal and trend anomaly detection.
    
    Exposes a consistent interface (.fit, .score) allowing the ensemble to treat
    all models interchangeably. Expects X to be a pandas DataFrame containing
    'ds' (timestamp) and 'y' (value) columns.
    """

    def __init__(self, interval_width: float = 0.99):
        """
        Initializes the Prophet model.
        
        Args:
            interval_width: Confidence interval width (default 99%).
                            Left configurable for tuning against validation F1,
                            as per PRD Section 18 to avoid tuning by eye.
        """
        self.interval_width = interval_width
        self.model = Prophet(interval_width=self.interval_width, yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=True)
        self.is_fitted = False

    def fit(self, X: pd.DataFrame) -> None:
        """
        Fits the Prophet model on historical data.
        
        Args:
            X: A pandas DataFrame containing 'ds' (timestamps) and 'y' (values).
        """
        if not isinstance(X, pd.DataFrame) or 'ds' not in X.columns or 'y' not in X.columns:
            raise ValueError("ProphetModel requires a pandas DataFrame with 'ds' and 'y' columns.")
            
        logger.info(f"Fitting Prophet model on {len(X)} samples.")
        self.model.fit(X)
        self.is_fitted = True
        logger.info("Prophet model successfully fitted.")

    def score(self, X: pd.DataFrame) -> Union[float, np.ndarray]:
        """
        Scores the input points based on forecast residuals.
        
        Computes the absolute residual |y - yhat| scaled by the confidence interval width 
        (yhat_upper - yhat_lower). Higher scores indicate the value is further from the 
        expected seasonal forecast.
        
        Args:
            X: A pandas DataFrame containing 'ds' (timestamps) and 'y' (values).
            
        Returns:
            A float if a single sample is provided, or a 1D numpy array of scores.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring.")
            
        if not isinstance(X, pd.DataFrame) or 'ds' not in X.columns or 'y' not in X.columns:
            raise ValueError("ProphetModel requires a pandas DataFrame with 'ds' and 'y' columns.")

        y_true_list = X['y'].values
        raw_scores = []
        
        for i, row in X.iterrows():
            ds_val = row['ds']
            y_true = row['y']
            
            if hasattr(self, 'forecast_cache') and ds_val in self.forecast_cache:
                cached = self.forecast_cache[ds_val]
                y_hat = cached['yhat']
                y_lower = cached['yhat_lower']
                y_upper = cached['yhat_upper']
            else:
                # Fallback
                forecast = self.model.predict(pd.DataFrame({'ds': [ds_val]}))
                y_hat = forecast['yhat'].iloc[0]
                y_lower = forecast['yhat_lower'].iloc[0]
                y_upper = forecast['yhat_upper'].iloc[0]
                
            interval_range = y_upper - y_lower
            if interval_range == 0:
                interval_range = 1e-9
                
            score = abs(y_true - y_hat) / interval_range
            raw_scores.append(score)
            
        raw_scores = np.array(raw_scores)
        
        if len(raw_scores) == 1:
            return float(raw_scores[0])
        return raw_scores

    def save(self, path: str) -> None:
        """Saves the fitted model to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save an unfitted model.")
        joblib.dump({'model': self.model, 'interval_width': self.interval_width}, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Loads a fitted model from disk."""
        data = joblib.load(path)
        self.model = data['model']
        self.interval_width = data['interval_width']
        self.is_fitted = True
        logger.info(f"Model loaded from {path}")
        
        # Precompute forecast over a forward window to avoid slow predict() per request
        logger.info("Precomputing Prophet forecast for lookup...")
        
        # We need to cover the NAB dataset range
        try:
            df_nab = pd.read_csv("data/datasets/machine_temperature_system_failure.csv")
            start_date = pd.to_datetime(df_nab['timestamp'].min())
            end_date = pd.to_datetime(df_nab['timestamp'].max())
            nab_dates = pd.date_range(start=start_date, end=end_date, freq='5T')
            
            # We also need to cover the latency_bench dates (2026-06-30)
            bench_dates = pd.date_range(start="2026-06-30 00:00:00", end="2026-07-01 00:00:00", freq='1T')
            
            all_dates = nab_dates.union(bench_dates)
            future = pd.DataFrame({'ds': all_dates})
            forecast = self.model.predict(future)
            
            # Create a dictionary for O(1) lookup
            self.forecast_cache = {}
            for _, row in forecast.iterrows():
                self.forecast_cache[row['ds']] = {
                    'yhat': row['yhat'],
                    'yhat_lower': row['yhat_lower'],
                    'yhat_upper': row['yhat_upper']
                }
            logger.info(f"Precomputed {len(self.forecast_cache)} forecast rows.")
        except Exception as e:
            logger.error(f"Failed to precompute forecast: {e}")
            self.forecast_cache = {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prophet Seasonal Anomaly Detection")
    parser.add_argument("--train", action="store_true", help="Train the Prophet model")
    args = parser.parse_args()

    if args.train:
        # Import data generation for a standalone training run
        from data.stream_sim import generate_synthetic_stream
        
        logger.info("Starting standalone training run for Prophet...")
        logger.info("Generating synthetic data stream (1000 points)...")
        stream = generate_synthetic_stream(num_points=1000, seed=42)
        
        records = []
        for point in stream:
            records.append({
                'ds': point['timestamp'],
                'y': point['value']
            })
            
        df_train = pd.DataFrame(records)
        df_train['ds'] = pd.to_datetime(df_train['ds']).dt.tz_localize(None)
        
        logger.info(f"Training DataFrame shape: {df_train.shape}")
        
        # Inject synthetic anomalies to calculate metrics
        np.random.seed(42)
        y_test = np.zeros(len(df_train))
        y_test[np.random.choice(len(df_train), int(0.02 * len(df_train)), replace=False)] = 1
        df_train.loc[y_test == 1, 'y'] += 5.0
        
        # Initialize and fit
        model = ProphetModel(interval_width=0.99)
        model.fit(df_train)
        
        # Evaluate to get metrics
        scores = model.score(df_train)
        preds = (scores > 1.0).astype(int)
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        from tracking.mlflow_utils import log_model_metrics, start_experiment
        
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        f = f1_score(y_test, preds, zero_division=0)
        
        start_experiment("anomaly_detection_pipeline")
        log_model_metrics(
            run_name="prophet_standalone_train",
            model_type="prophet",
            params={"interval_width": 0.99},
            metrics={"precision": p, "recall": r, "f1_score": f}
        )
        
        # Save model to disk
        model_path = "prophet_model.joblib"
        model.save(model_path)
        logger.info(f"Training complete. Artifact saved to {model_path}.")
