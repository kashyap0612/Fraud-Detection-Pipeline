import sys
import os
import time
import pytest
from fastapi.testclient import TestClient

# Add src/ to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from app import app, load_model

# Force load the model artifacts if they exist
load_model()

client = TestClient(app)

def test_health_check():
    """
    Test the health check endpoint.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data

def test_single_prediction():
    """
    Test the prediction endpoint with a dummy card transaction.
    """
    # Check if model is loaded before asserting prediction behavior
    health_resp = client.get("/health").json()
    if not health_resp["model_loaded"]:
        pytest.skip("Model not trained yet, skipping prediction test.")
        
    payload = {
        "TransactionID": 1000001,
        "TransactionDT": 86400,
        "TransactionAmt": 150.50,
        "ProductCD": "W",
        "card1": 13926,
        "card4": "visa",
        "card6": "debit"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_id"] == 1000001
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert "prediction_latency_ms" in data
    assert data["prediction_latency_ms"] < 300.0  # Latency check (target < 300ms)

def test_batch_prediction():
    """
    Test batch prediction endpoint.
    """
    health_resp = client.get("/health").json()
    if not health_resp["model_loaded"]:
        pytest.skip("Model not trained yet, skipping batch prediction test.")
        
    payload = {
        "transactions": [
            {
                "TransactionID": 1000002,
                "TransactionDT": 86500,
                "TransactionAmt": 45.00,
                "ProductCD": "W",
                "card1": 13926,
                "card4": "visa",
                "card6": "debit"
            },
            {
                "TransactionID": 1000003,
                "TransactionDT": 86600,
                "TransactionAmt": 999.99,
                "ProductCD": "W",
                "card1": 4444,
                "card4": "discover",
                "card6": "credit"
            }
        ]
    }
    
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["batch_size"] == 2
    assert len(data["predictions"]) == 2
    assert "total_latency_ms" in data

def test_latency_benchmark():
    """
    Benchmark the prediction endpoint to ensure average prediction latency is under 300ms.
    """
    health_resp = client.get("/health").json()
    if not health_resp["model_loaded"]:
        pytest.skip("Model not trained yet, skipping latency benchmark.")
        
    payload = {
        "TransactionID": 1234567,
        "TransactionDT": 90000,
        "TransactionAmt": 120.00,
        "ProductCD": "W",
        "card1": 13926,
        "card4": "visa",
        "card6": "debit"
    }
    
    # Warm up
    client.post("/predict", json=payload)
    
    # Benchmark over 100 runs
    latencies = []
    for _ in range(100):
        t0 = time.time()
        response = client.post("/predict", json=payload)
        t1 = time.time()
        latencies.append((t1 - t0) * 1000) # milliseconds
        
    avg_latency = sum(latencies) / len(latencies)
    print(f"\nAverage prediction latency over 100 requests: {avg_latency:.2f} ms")
    assert avg_latency < 300.0, f"Average latency is {avg_latency:.2f}ms, which exceeds 300ms"
