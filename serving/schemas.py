"""Pydantic request / response contracts for the fraud-scoring API.

Design choices
* Required: the fields every payment switch always has (id, time, amount,
  merchant category, channel, country).  Everything else is Optional and is
  imputed by the fitted pipeline, so partial payloads still score.
* Hard validation (422) for values that are *impossible* (negative amounts,
  NaN/inf, malformed timestamps, bad country codes, unknown channel enum).
* Soft handling for values that are *unusual but possible* (unseen merchant
  category, very large amount within limits): accepted, scored, and surfaced in
  the response ``warnings`` list.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Channel = Literal["pos", "online", "contactless", "atm"]
CountryCode = Field(pattern=r"^[A-Za-z]{2}$", description="ISO-3166 alpha-2 code")


class Transaction(BaseModel):
    model_config = ConfigDict(
        extra="ignore", str_strip_whitespace=True,
        json_schema_extra={"example": {
            "transaction_id": "T12345678", "timestamp": "2026-06-10T02:14:00",
            "customer_id": "C000123", "amount": 899.0, "merchant_category": "electronics",
            "channel": "online", "country": "NG", "home_country": "IN", "card_present": False,
            "device_type": "unknown", "customer_age": 34, "account_age_days": 420,
            "distance_from_home_km": 7600.0, "txn_count_1h": 3, "txn_count_24h": 5,
            "avg_amount_30d": 42.5, "seconds_since_last_txn": 240}},
    )

    transaction_id: str = Field(min_length=1, max_length=64)
    timestamp: datetime
    amount: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    merchant_category: str = Field(min_length=1, max_length=40)
    channel: Channel
    country: str = CountryCode

    customer_id: Optional[str] = Field(default=None, max_length=64)
    home_country: Optional[str] = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    card_present: Optional[bool] = None
    device_type: Optional[str] = Field(default=None, max_length=40)
    customer_age: Optional[float] = Field(default=None, ge=0, le=120, allow_inf_nan=False)
    account_age_days: Optional[float] = Field(default=None, ge=0, le=36_500, allow_inf_nan=False)
    distance_from_home_km: Optional[float] = Field(default=None, ge=0, le=25_000, allow_inf_nan=False)
    txn_count_1h: Optional[int] = Field(default=None, ge=0, le=10_000)
    txn_count_24h: Optional[int] = Field(default=None, ge=0, le=100_000)
    avg_amount_30d: Optional[float] = Field(default=None, ge=0, le=1_000_000, allow_inf_nan=False)
    seconds_since_last_txn: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    transaction_id: str
    fraud_score: float = Field(ge=0, le=1)
    is_fraud: bool
    decision: Literal["approve", "review", "block"]
    threshold: float
    scoring_source: Literal["model", "fallback_rule"]
    model_version: str
    warnings: list[str] = []


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    n: int
    latency_ms: float


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    fallback_active: bool
    circuit_open: bool
    uptime_s: float
    requests_served: int
    model_errors: int
