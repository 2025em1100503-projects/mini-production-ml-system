"""Feature engineering and custom transformers.

Everything here is either
  * stateless and row-wise (``engineer_features``) – safe to apply anywhere, or
  * a scikit-learn transformer whose state is learned in ``fit`` – and is therefore
    only ever fitted on the training partition inside the serialized Pipeline.

The functions are importable at module level so joblib can unpickle the pipeline
in the API / batch scorer without the training code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature derivation; tolerant to missing optional columns."""
    # Built column-by-column into a dict and assembled once: avoids repeated
    # DataFrame copies / block consolidation, which dominate single-row latency.
    n = len(df)
    idx = df.index
    cols: dict[str, np.ndarray] = {}
    nan = np.full(n, np.nan)
    for col in config.RAW_NUMERIC:
        cols[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) if col in df else nan
    cat: dict[str, np.ndarray] = {}
    for col in config.RAW_CATEGORICAL:
        if col in df:
            v = df[col].to_numpy(dtype=object)
            # normalise free-text categories; anything non-string -> NaN for the imputer
            cat[col] = np.array([x.strip().lower() if isinstance(x, str) else np.nan for x in v], dtype=object)
        else:
            cat[col] = np.full(n, np.nan, dtype=object)

    raw_ts = df[config.TIME_COL] if config.TIME_COL in df else pd.Series([None] * n, index=idx)
    if not pd.api.types.is_datetime64_any_dtype(raw_ts):
        raw_ts = pd.to_datetime(raw_ts, errors="coerce", format="mixed")
    hour = raw_ts.dt.hour.to_numpy(dtype=float)
    cols["log_amount"] = np.log1p(np.clip(cols["amount"], 0, None))
    avg = cols["avg_amount_30d"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cols["amount_to_avg_ratio"] = np.where(avg > 0, np.clip(cols["amount"], 0, None) / avg, np.nan)
    cols["hour"] = hour
    cols["is_night"] = np.where(np.isnan(hour), np.nan, (hour < 6).astype(float))
    cols["day_of_week"] = raw_ts.dt.dayofweek.to_numpy(dtype=float)
    c, h = cat["country"], cat["home_country"]
    missing = pd.isna(c) | pd.isna(h)
    cols["is_international"] = np.where(missing, np.nan, (c != h).astype(float))
    cp = df["card_present"].to_numpy(dtype=object) if "card_present" in df else np.full(n, None, dtype=object)
    lut = {True: 1.0, False: 0.0, "true": 1.0, "false": 0.0, "True": 1.0, "False": 0.0, 1: 1.0, 0: 0.0}
    cols["card_present_int"] = np.array([lut.get(x, np.nan) if not (isinstance(x, float) and np.isnan(x)) else np.nan
                                         for x in cp], dtype=float)
    data = {k: cols[k] for k in config.MODEL_NUMERIC}
    data.update({k: cat[k] for k in config.MODEL_CATEGORICAL})
    return pd.DataFrame(data, index=idx)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns to [q_low, q_high] quantiles learned on *train*.

    Protects the model from extreme outliers at inference time (e.g. a 10^7 USD
    amount) without having seen them during training.
    """

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.q_low, axis=0)
        self.upper_ = np.nanquantile(arr, self.q_high, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def engineered_feature_names(transformer=None, input_features=None) -> list[str]:
    """Output column names of ``engineer_features`` (used by FunctionTransformer)."""
    return config.MODEL_NUMERIC + config.MODEL_CATEGORICAL
