"""Central configuration: paths, schema definition, split cut-offs and business costs.

Keeping these in one place means training, batch scoring and the API all agree on
the same feature contract.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

RAW_FILE = DATA_DIR / "transactions.csv"
DRIFT_FILE = DATA_DIR / "transactions_production_drift.csv"
SPLIT_DIR = DATA_DIR / "splits"

MODEL_FILE = ARTIFACT_DIR / "fraud_model.joblib"
BASELINE_FILE = ARTIFACT_DIR / "baseline_logreg.joblib"
METADATA_FILE = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_PROFILE_FILE = ARTIFACT_DIR / "reference_profile.json"

RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Raw input contract (what an upstream payment switch / feature store sends)
# --------------------------------------------------------------------------- #
ID_COL = "transaction_id"
TIME_COL = "timestamp"
TARGET = "is_fraud"

RAW_NUMERIC = [
    "amount",
    "customer_age",
    "account_age_days",
    "distance_from_home_km",
    "txn_count_1h",
    "txn_count_24h",
    "avg_amount_30d",
    "seconds_since_last_txn",
]
RAW_CATEGORICAL = ["merchant_category", "channel", "device_type", "country", "home_country"]
RAW_BOOLEAN = ["card_present"]

# Engineered (stateless, row-wise) features produced by src.features.engineer_features
ENGINEERED_NUMERIC = [
    "log_amount",
    "amount_to_avg_ratio",
    "hour",
    "is_night",
    "day_of_week",
    "is_international",
    "card_present_int",
]

MODEL_NUMERIC = RAW_NUMERIC + ENGINEERED_NUMERIC
MODEL_CATEGORICAL = ["merchant_category", "channel", "device_type", "country"]

# --------------------------------------------------------------------------- #
# Temporal split (days since start of the 180-day observation window)
# --------------------------------------------------------------------------- #
DATA_START = "2026-01-01"
N_DAYS = 180
TRAIN_END_DAY = 126   # days [0, 126)  -> train   (~70 %)
VAL_END_DAY = 153     # days [126,153) -> validation (~15 %)
# days [153, 180) -> test (~15 %)

# --------------------------------------------------------------------------- #
# Business cost model used for threshold selection
# --------------------------------------------------------------------------- #
FP_COST = 15.0        # analyst review + customer friction per false alert (USD)
FN_COST_FACTOR = 1.0  # a missed fraud costs the full transaction amount
