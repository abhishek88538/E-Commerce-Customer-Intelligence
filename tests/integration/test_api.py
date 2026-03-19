"""
API Integration tests for FastAPI endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_readiness_probe():
    response = client.get("/ready")
    assert response.status_code == 200
    assert "ready" in response.json()

def test_predict_churn_no_model():
    """Test 503 behavior when model is not loaded (mock startup)."""
    payload = {
        "customer_id": 123,
        "recency": 10,
        "frequency": 5,
        "monetary": 100.0,
        "avg_order_value": 20.0,
        "customer_lifetime_days": 100,
        "purchase_rate": 0.05
    }
    response = client.post("/predict/churn", json=payload)
    # Since we didn't mock the model registry load in conftest, it should be 503 Service Unavailable
    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"]

def test_recommend_validation_error():
    """Test 422 behavior for invalid input."""
    response = client.get("/recommend/invalid_customer_id?top_n=500")
    assert response.status_code == 422
