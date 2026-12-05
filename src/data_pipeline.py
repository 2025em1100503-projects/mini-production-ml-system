"""Ingestion, validation, leak-free temporal split and preprocessing definition.

Split policy
------------
Fraud labels arrive over time and the history features (velocity, 30-day average)
are time dependent, so a random/stratified split would let the model train on
events that happen *after* the ones it is evaluated on (look-ahead bias).  We
therefore cut strictly on event time:

    train : days [0, 126)   validation : [126, 153)   test : [153, 180)

The fraud prevalence of each partition is reported to confirm the minority class
is represented in every split (the role stratification would otherwise play).

Leakage safeguards
------------------
* history features are computed causally (closed='left' windows) upstream
* every stateful transformer (imputer, clipper, scaler, one-hot encoder) lives
  inside one sklearn Pipeline that is fitted on the training partition only and
  merely applied to validation / test / inference data.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import QuantileClipper, engineer_features, engineered_feature_names

log = logging.getLogger("data_pipeline")

REQUIRED_COLS = [config.ID_COL, config.TIME_COL, "amount", "merchant_category", "channel"]


def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[config.TIME_COL])
    missing = [c for c in REQUIRED_COLS + [config.TARGET] if c not in df]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    before = len(df)
    df = df.drop_duplicates(subset=config.ID_COL)
    df = df[df["amount"] > 0]
    log.info("loaded %d rows (%d dropped by validation)", len(df), before - len(df))
    return df.sort_values(config.TIME_COL, kind="mergesort").reset_index(drop=True)


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    start = pd.Timestamp(config.DATA_START)
    day = (df[config.TIME_COL] - start).dt.days
    parts = {
        "train": df[day < config.TRAIN_END_DAY],
        "val": df[(day >= config.TRAIN_END_DAY) & (day < config.VAL_END_DAY)],
        "test": df[day >= config.VAL_END_DAY],
    }
    # hard guarantee: no temporal overlap between partitions
    assert parts["train"][config.TIME_COL].max() < parts["val"][config.TIME_COL].min()
    assert parts["val"][config.TIME_COL].max() < parts["test"][config.TIME_COL].min()
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def split_summary(parts: dict[str, pd.DataFrame]) -> dict:
    total = sum(len(p) for p in parts.values())
    return {
        k: {
            "rows": int(len(p)),
            "share": round(len(p) / total, 4),
            "fraud": int(p[config.TARGET].sum()),
            "fraud_rate_pct": round(100 * p[config.TARGET].mean(), 4),
            "start": str(p[config.TIME_COL].min()),
            "end": str(p[config.TIME_COL].max()),
        }
        for k, p in parts.items()
    }


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Feature engineering + column transforms. Fit on TRAIN only."""
    num_steps = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("clip", QuantileClipper()),
    ]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                 sparse_output=False)),
    ])
    cols = ColumnTransformer(
        [("num", Pipeline(num_steps), config.MODEL_NUMERIC),
         ("cat", cat_pipe, config.MODEL_CATEGORICAL)],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(engineer_features, feature_names_out=engineered_feature_names)),
        ("columns", cols),
    ])


def xy(df: pd.DataFrame):
    return df.drop(columns=[config.TARGET]), df[config.TARGET].to_numpy()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    argparse.ArgumentParser(description="Create leak-free temporal splits").parse_args()
    df = load_raw()
    parts = temporal_split(df)
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(config.SPLIT_DIR / f"{name}.csv", index=False)
    summary = split_summary(parts)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        log.info("%-5s rows=%-7d fraud=%-4d rate=%.3f%%  %s -> %s", k, v["rows"], v["fraud"],
                 v["fraud_rate_pct"], v["start"][:10], v["end"][:10])


if __name__ == "__main__":
    np.random.seed(config.RANDOM_SEED)
    main()
