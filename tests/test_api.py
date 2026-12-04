from fastapi.testclient import TestClient
from api.main import app

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["model_loaded"] is True

def test_predict():
    with TestClient(app) as client:
        payload = {
            "gspc": 0.001, "gold": -0.002, "eurusd": 0.0005,
            "btc": 0.015, "oil": -0.01
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert "predicted_volatility" in response.json()

def test_invalid_input():
    with TestClient(app) as client:
        payload = {"gspc": "not_a_number"}  # Donnee invalide
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
