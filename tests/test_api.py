import importlib

import numpy as np
from fastapi.testclient import TestClient


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_high_risk_is_flagged(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_score"] <= 1
    assert body["scoring_source"] == "model"
    assert body["decision"] == "block"
    assert "x-process-time-ms" in r.headers


def test_low_risk_is_approved(client):
    txn = {"transaction_id": "ok1", "timestamp": "2026-06-10T13:00:00", "amount": 23.4,
           "merchant_category": "grocery", "channel": "contactless", "country": "IN",
           "home_country": "IN", "card_present": True, "device_type": "pos_terminal",
           "distance_from_home_km": 2.1, "txn_count_1h": 0, "txn_count_24h": 1,
           "avg_amount_30d": 30.0, "seconds_since_last_txn": 80000, "customer_age": 40,
           "account_age_days": 900}
    body = client.post("/predict", json=txn).json()
    assert body["decision"] == "approve"


def test_missing_optional_fields_are_imputed(client):
    txn = {"transaction_id": "m1", "timestamp": "2026-06-10T13:00:00", "amount": 50,
           "merchant_category": "restaurant", "channel": "pos", "country": "IN"}
    body = client.post("/predict", json=txn).json()
    assert any(w.startswith("imputed:") for w in body["warnings"])


def test_unseen_category_scored_with_warning(client, payload):
    payload["merchant_category"] = "crypto_exchange"
    body = client.post("/predict", json=payload).json()
    assert body["scoring_source"] == "model"
    assert any("unseen_category:merchant_category" in w for w in body["warnings"])


def test_extreme_amount_is_clipped_not_crashing(client, payload):
    payload["amount"] = 999_999.0
    body = client.post("/predict", json=payload).json()
    assert "out_of_training_range:amount" in body["warnings"]
    assert np.isfinite(body["fraud_score"])


def test_guardrail_escalates_out_of_range_velocity(client):
    txn = {"transaction_id": "v1", "timestamp": "2026-06-10T13:00:00", "amount": 40,
           "merchant_category": "restaurant", "channel": "pos", "country": "IN", "home_country": "IN",
           "card_present": True, "txn_count_1h": 9000, "txn_count_24h": 9000}
    body = client.post("/predict", json=txn).json()
    assert body["decision"] == "review"
    assert "out_of_training_range:txn_count_1h" in body["warnings"]


def test_malformed_payloads_return_422(client, payload):
    payload["amount"] = -10
    r = client.post("/predict", json=payload)
    assert r.status_code == 422 and r.json()["errors"][0]["field"] == "amount"
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_batch_endpoint(client, payload):
    items = [dict(payload, transaction_id=f"b{i}") for i in range(25)]
    r = client.post("/predict/batch", json={"transactions": items})
    assert r.status_code == 200 and r.json()["n"] == 25


def test_fallback_when_model_unavailable(monkeypatch, payload):
    monkeypatch.setenv("FRAUD_FORCE_FALLBACK", "1")
    import serving.app as appmod
    importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        body = c.post("/predict", json=payload).json()
        assert body["scoring_source"] == "fallback_rule"
        assert body["decision"] in {"approve", "review"}  # never auto-block on fallback
    monkeypatch.delenv("FRAUD_FORCE_FALLBACK")
    importlib.reload(appmod)


def test_model_exception_triggers_fallback_and_circuit_breaker(payload):
    import serving.app as appmod
    with TestClient(appmod.app) as c:
        svc = c.app.state.svc

        class Broken:
            def predict_proba(self, X):
                raise RuntimeError("simulated model failure")

        good = svc.model
        svc.model = Broken()
        try:
            for _ in range(3):
                body = c.post("/predict", json=payload).json()
                assert body["scoring_source"] == "fallback_rule"
            assert c.get("/health").json()["circuit_open"] is True
        finally:
            svc.model = good
            svc._open_until = 0.0
