from fastapi.testclient import TestClient
from api.main import app
import pytest

HEADERS = {"X-API-Key": "secret-key-etudiant-emsi"}

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

def test_predict_vix_only():
    with TestClient(app) as client:
        payload = {"vix": 20.0}
        response = client.post("/predict", json=payload, headers=HEADERS)
        assert response.status_code == 200
        assert "predicted_volatility" in response.json()
        assert response.json()["vix_source"] == "user_input"

def test_predict_with_override():
    with TestClient(app) as client:
        payload = {"vix": 15.0, "rv_lag0": 0.1}
        response = client.post("/predict", json=payload, headers=HEADERS)
        assert response.status_code == 200
        assert response.json()["rv_lag0_source"] == "user_override"

def test_invalid_input():
    with TestClient(app) as client:
        payload = {"vix": "not_a_number"}
        response = client.post("/predict", json=payload, headers=HEADERS)
        assert response.status_code == 422

def test_missing_vix_fetches_live():
    # Le test a ete mis a jour : sans VIX, l'API doit chercher le VIX en direct (200)
    with TestClient(app) as client:
        response = client.post("/predict", json={}, headers=HEADERS)
        assert response.status_code == 200
        assert response.json()["vix_source"] == "live_market_data"

def test_unauthorized():
    with TestClient(app) as client:
        payload = {"vix": 20.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 401

def test_bad_api_key():
    with TestClient(app) as client:
        payload = {"vix": 20.0}
        headers = {"X-API-Key": "wrong-key"}
        response = client.post("/predict", json=payload, headers=headers)
        assert response.status_code == 403

def test_get_calendar():
    with TestClient(app) as client:
        response = client.get("/calendar?limit=3")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

def test_get_news():
    with TestClient(app) as client:
        response = client.get("/news?limit=3")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
