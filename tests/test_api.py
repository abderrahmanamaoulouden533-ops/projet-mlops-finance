from fastapi.testclient import TestClient
from api.main import app

# On definit la cle API attendue par l'API
HEADERS = {"X-API-Key": "secret-key-etudiant-emsi"}

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["model_loaded"] is True

def test_predict():
    with TestClient(app) as client:
        # Payload mis a jour avec les 12 variables du modele v4
        payload = {
            "gspc": 0.001, "fchi": 0.0, "gold": -0.002, "eurusd": 0.0005,
            "usdjpy": 0.0, "btc": 0.015, "eth": 0.01, "oil": -0.01,
            "masi": 0.0, "vix": 20.0, "treasury": 3.0, "sentiment": 0.0
        }
        response = client.post("/predict", json=payload, headers=HEADERS)
        assert response.status_code == 200
        assert "predicted_volatility" in response.json()

def test_invalid_input():
    with TestClient(app) as client:
        # Donnee invalide (gspc est un string au lieu d'un float)
        payload = {"gspc": "not_a_number"}
        response = client.post("/predict", json=payload, headers=HEADERS)
        assert response.status_code == 422

def test_unauthorized():
    with TestClient(app) as client:
        # Test sans cle API
        payload = {
            "gspc": 0.001, "fchi": 0.0, "gold": -0.002, "eurusd": 0.0005,
            "usdjpy": 0.0, "btc": 0.015, "eth": 0.01, "oil": -0.01,
            "masi": 0.0, "vix": 20.0, "treasury": 3.0, "sentiment": 0.0
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 401
