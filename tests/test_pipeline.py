import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_pipeline import build_preprocessor, temporal_split
from src.features import QuantileClipper, engineer_features

HAVE_SPLITS = (config.SPLIT_DIR / "test.csv").exists()


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp(config.DATA_START) + pd.to_timedelta(np.sort(rng.integers(0, 180 * 86400, n)), unit="s")
    return pd.DataFrame({
        "transaction_id": [f"t{i}" for i in range(n)], "timestamp": ts,
        "amount": rng.lognormal(3, 1, n), "customer_age": rng.integers(18, 80, n).astype(float),
        "account_age_days": rng.integers(10, 3000, n), "distance_from_home_km": rng.gamma(1, 10, n),
        "txn_count_1h": rng.integers(0, 3, n), "txn_count_24h": rng.integers(0, 8, n),
        "avg_amount_30d": rng.lognormal(3, .5, n), "seconds_since_last_txn": rng.gamma(1, 5e4, n),
        "merchant_category": rng.choice(["grocery", "fuel", "travel"], n),
        "channel": rng.choice(["pos", "online"], n), "device_type": rng.choice(["mobile", "pos_terminal"], n),
        "country": rng.choice(["IN", "US"], n), "home_country": "IN", "card_present": rng.random(n) > .5,
        "is_fraud": (rng.random(n) < 0.05).astype(int),
    })


def test_temporal_split_has_no_overlap_and_is_complete():
    df = _toy()
    parts = temporal_split(df)
    assert parts["train"]["timestamp"].max() < parts["val"]["timestamp"].min()
    assert parts["val"]["timestamp"].max() < parts["test"]["timestamp"].min()
    assert sum(len(p) for p in parts.values()) == len(df)


def test_preprocessor_statistics_come_from_train_only():
    df = _toy()
    parts = temporal_split(df)
    test = parts["test"].copy()
    test["amount"] = 1e6  # wildly different test distribution
    pre = build_preprocessor().fit(parts["train"].drop(columns="is_fraud"))
    imp = pre.named_steps["columns"].named_transformers_["num"].named_steps["impute"]
    amount_idx = config.MODEL_NUMERIC.index("amount")
    assert imp.statistics_[amount_idx] == pytest.approx(parts["train"]["amount"].median())
    clip = pre.named_steps["columns"].named_transformers_["num"].named_steps["clip"]
    assert clip.upper_[amount_idx] <= parts["train"]["amount"].max()
    out = pre.transform(test.drop(columns="is_fraud"))
    assert np.isfinite(out).all()


def test_engineer_features_tolerates_missing_columns_and_garbage():
    raw = pd.DataFrame([{"timestamp": "garbage", "amount": "12.5", "merchant_category": "  Grocery "}])
    f = engineer_features(raw)
    assert list(f.columns) == config.MODEL_NUMERIC + config.MODEL_CATEGORICAL
    assert f.loc[0, "merchant_category"] == "grocery"
    assert np.isnan(f.loc[0, "hour"])


def test_quantile_clipper():
    X = np.arange(1000, dtype=float).reshape(-1, 1)
    c = QuantileClipper(0.01, 0.99).fit(X)
    assert c.transform([[1e9]])[0, 0] == pytest.approx(c.upper_[0])


@pytest.mark.skipif(not HAVE_SPLITS, reason="run the pipeline first")
def test_artifact_integrity_and_api_batch_parity(client):
    model = joblib.load(config.MODEL_FILE)
    meta = json.loads(config.METADATA_FILE.read_text())
    assert 0 < meta["decision_threshold"] < 1
    sample = pd.read_csv(config.SPLIT_DIR / "test.csv", nrows=50)
    batch_scores = model.predict_proba(sample.drop(columns="is_fraud"))[:, 1]
    again = model.predict_proba(sample.drop(columns="is_fraud"))[:, 1]
    np.testing.assert_array_equal(batch_scores, again)  # deterministic
    payload = json.loads(sample.drop(columns="is_fraud").to_json(orient="records"))
    for p in payload:
        p["timestamp"] = pd.Timestamp(p["timestamp"], unit="ms").isoformat() if isinstance(p["timestamp"], (int, float)) else p["timestamp"]
    api = client.post("/predict/batch", json={"transactions": payload}).json()["predictions"]
    np.testing.assert_allclose([p["fraud_score"] for p in api], batch_scores, rtol=1e-6, atol=1e-9)
