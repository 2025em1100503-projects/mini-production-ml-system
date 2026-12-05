"""Interpretable heuristic baseline.

The same rule is reused by the API as the *fallback scorer* when the ML model
cannot be loaded or raises at inference time, so the service degrades to a known,
auditable behaviour instead of failing open or closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import engineer_features

RISKY_CATEGORIES = {"electronics", "jewelry", "gaming", "online_retail", "travel"}
RULE_THRESHOLD = 0.5

# (description, weight) – documented in the report
RULES = [
    ("amount > 4x customer's 30-day average", 0.30),
    ("transaction country differs from home country", 0.25),
    ("2+ transactions in the previous hour", 0.20),
    ("card-not-present (online) transaction", 0.10),
    ("high-risk merchant category", 0.10),
    ("night-time (00:00-05:59)", 0.10),
    ("unknown / missing device", 0.10),
]


def rule_score(raw: pd.DataFrame) -> np.ndarray:
    """Additive risk score in [0, 1]; NaN-tolerant (missing => rule not triggered)."""
    f = engineer_features(raw)
    s = np.zeros(len(f))
    s += 0.30 * (f["amount_to_avg_ratio"].fillna(0) > 4)
    s += 0.25 * (f["is_international"].fillna(0) == 1)
    s += 0.20 * (f["txn_count_1h"].fillna(0) >= 2)
    s += 0.10 * (f["card_present_int"].fillna(1) == 0)
    s += 0.10 * f["merchant_category"].isin(RISKY_CATEGORIES)
    s += 0.10 * (f["is_night"].fillna(0) == 1)
    s += 0.10 * (f["device_type"].isna() | (f["device_type"] == "unknown"))
    return np.clip(s, 0, 1)
