from fastapi.testclient import TestClient
from api.main import app

HEADERS = {"X-API-Key": "secret-key-etudiant-emsi"}
VALID_PAYLOAD = {"vix": 20.0}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["rv_cache_ready"] is True


def test_predict_vix_only():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID_PAYLOAD, headers=HEADERS)
        assert r.status_code == 200
        body = r.json()
        assert "predicted_volatility" in body
        assert 0.0 < body["predicted_volatility"] < 2.0
        assert body["rv_lag0_source"] == "auto_from_data"


def test_predict_with_override():
    with TestClient(app) as client:
        payload = {"vix": 20.0, "rv_lag0": 0.10}
        r = client.post("/predict", json=payload, headers=HEADERS)
        assert r.status_code == 200
        assert r.json()["rv_lag0_source"] == "user_override"


def test_invalid_input():
    with TestClient(app) as client:
        r = client.post("/predict", json={"vix": "not_a_number"}, headers=HEADERS)
        assert r.status_code == 422


def test_missing_vix():
    with TestClient(app) as client:
        r = client.post("/predict", json={}, headers=HEADERS)
        assert r.status_code == 422


def test_unauthorized():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID_PAYLOAD)
        assert r.status_code in (401, 403)


def test_bad_api_key():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID_PAYLOAD, headers={"X-API-Key": "wrong"})
        assert r.status_code == 403



def test_get_calendar():
    with TestClient(app) as client:
        r = client.get("/calendar")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

def test_get_news():
    with TestClient(app) as client:
        r = client.get("/news")
        assert r.status_code == 200
        assert isinstance(r.json(), list)
