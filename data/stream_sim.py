import math
import random
from datetime import datetime, timedelta
from typing import Iterator, Dict, Any, Optional

def generate_synthetic_stream(
    start_time: Optional[datetime] = None,
    interval: timedelta = timedelta(minutes=5),
    num_points: Optional[int] = None,
    anomaly_rate: float = 0.02,
    seed: Optional[int] = None
) -> Iterator[Dict[str, Any]]:
    """
    Generate a synthetic time series stream.
    
    Produces a sine wave with Gaussian noise and injected anomalies.
    
    Args:
        start_time: The starting timestamp for the stream.
        interval: The time between each point.
        num_points: The maximum number of points to generate (None for infinite).
        anomaly_rate: Probability of an anomaly at each step.
        seed: Random seed for reproducibility.
        
    Yields:
        Dict containing timestamp (ISO8601), value, and is_anomaly flag.
    """
    if seed is not None:
        random.seed(seed)
        
    current_time = start_time or datetime.utcnow()
    count = 0
    
    # Sine wave parameters
    period = 288  # 1 day at 5-minute intervals
    amplitude = 10.0
    baseline = 50.0
    noise_std = 1.0
    
    while True:
        if num_points is not None and count >= num_points:
            break
            
        # Base signal
        phase = (count % period) / period * 2 * math.pi
        signal = baseline + amplitude * math.sin(phase)
        
        # Noise
        noise = random.gauss(0, noise_std)
        value = signal + noise
        
        # Inject anomaly
        is_anomaly = False
        if random.random() < anomaly_rate:
            is_anomaly = True
            # Randomly spike up or down
            spike = random.uniform(3, 6) * noise_std * random.choice([1, -1])
            value += spike
            
        yield {
            "timestamp": current_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "value": round(value, 4),
            "is_anomaly": is_anomaly
        }
        
        current_time += interval
        count += 1

if __name__ == "__main__":
    # Simple test for the generator
    gen = generate_synthetic_stream(num_points=10, seed=42)
    for point in gen:
        print(point)
