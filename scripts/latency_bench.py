import time
import numpy as np
import logging
from fastapi.testclient import TestClient
from api.main import app

# Silence verbose middleware logging during benchmark
logging.getLogger("api.middleware").setLevel(logging.WARNING) 
logging.getLogger("api.main").setLevel(logging.INFO)

def run_benchmark():
    print("Initializing test client (loading models)...")
    with TestClient(app) as client:
        # Check health
        health = client.get("/health")
        if health.status_code != 200 or len(health.json()["models_loaded"]) != 3:
            print("ERROR: Models not fully loaded! Ensure you have trained the models first.")
            print(f"Health check: {health.json()}")
            return
            
        print("Starting 1000-request latency benchmark...")
        latencies = []
        
        for i in range(1000):
            # Advance timestamp by 1 minute each time
            minute = i % 60
            hour = (i // 60) % 24
            payload = {
                "timestamp": f"2026-06-30T{hour:02d}:{minute:02d}:00Z",
                "value": float(np.random.normal(10, 2))
            }
            start = time.perf_counter()
            resp = client.post("/predict", json=payload)
            latencies.append((time.perf_counter() - start) * 1000)
            
            if resp.status_code != 200:
                print(f"Error at request {i}: {resp.status_code} - {resp.json()}")
                break
                
        latencies = np.array(latencies)
        p50 = np.percentile(latencies, 50)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        
        print("\n=== Latency Benchmark Results ===")
        print(f"Total Requests: {len(latencies)}")
        print(f"p50: {p50:.3f} ms")
        print(f"p95: {p95:.3f} ms")
        print(f"p99: {p99:.3f} ms")
        
        if p99 > 50.0:
            print("\nWARNING: p99 latency exceeds 50ms!")
        else:
            print("\nSUCCESS: Latency within target (< 50ms p99)")

if __name__ == "__main__":
    run_benchmark()
