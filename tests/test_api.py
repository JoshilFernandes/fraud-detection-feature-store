"""
Smoke tests for the serving API. Requires Redis running and the feature
store materialized + a trained model present (see README setup steps).

Run:
    pytest tests/test_api.py
"""
from fastapi.testclient import TestClient

from serving.app import app


def test_health():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_predict_returns_probability():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"user_id": 1, "amount": 120.0, "merchant_category": "grocery"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert "features_used" in body


def test_predict_rejects_negative_amount():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"user_id": 1, "amount": -5.0, "merchant_category": "grocery"},
        )
        assert resp.status_code == 422
