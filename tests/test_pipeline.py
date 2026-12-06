from fastapi.testclient import TestClient

from app.main import app
from src.preprocessing import clean_text


# --- 1. Preprocessing Unit Tests ---

def test_clean_text_preserves_negation():
    cleaned = clean_text("I don't care about this!")
    assert "not" in cleaned.split()
    assert "care" in cleaned.split()


def test_clean_text_strips_urls_and_mentions():
    cleaned = clean_text("Check https://example.com @PlayStation #AwesomeLaunch!")
    assert "http" not in cleaned
    assert "playstation" not in cleaned
    assert "awesomelaunch" in cleaned


def test_clean_text_handles_empty_and_none():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


# --- 2. FastAPI Endpoint & Routing Tests ---

def test_home_page_and_health():
    # Using "with TestClient(app)" triggers FastAPI's startup lifespan to load the model
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["confidence_threshold"] == 0.58


def test_predict_confident_positive_and_negative():
    with TestClient(app) as client:
        pos = client.post("/predict", json={"text": "I really like this update"})
        assert pos.status_code == 200
        assert pos.json()["sentiment"] == "Positive"
        assert pos.json()["status"] == "confident"

        neg = client.post("/predict", json={"text": "I don't like games"})
        assert neg.status_code == 200
        assert neg.json()["sentiment"] == "Negative"
        assert neg.json()["status"] == "confident"


def test_predict_neutral_and_url_only_routing():
    with TestClient(app) as client:
        neutral = client.post("/predict", json={"text": "The meeting is at 4pm today."})
        assert neutral.status_code == 200
        assert neutral.json()["sentiment"] == "Neutral"
        assert neutral.json()["status"] == "needs_review"

        url_only = client.post("/predict", json={"text": "https://example.com"})
        assert url_only.status_code == 200
        assert url_only.json()["sentiment"] == "Neutral"
        assert url_only.json()["status"] == "needs_review"


def test_predict_rejects_blank_input():
    with TestClient(app) as client:
        resp = client.post("/predict", json={"text": "    "})
        assert resp.status_code == 422


def test_predict_batch():
    with TestClient(app) as client:
        resp = client.post(
            "/predict-batch",
            json={"texts": ["I really like this update", "I don't like games"]},
        )
        assert resp.status_code == 200
        preds = resp.json()["predictions"]
        assert len(preds) == 2
        assert preds[0]["sentiment"] == "Positive"
        assert preds[1]["sentiment"] == "Negative"