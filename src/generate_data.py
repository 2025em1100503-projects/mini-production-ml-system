"""Seeded generator for a realistic card-transaction stream with rare fraud.

Why synthetic?  Public fraud sets (e.g. the Kaggle ULB credit-card set) ship only
PCA-anonymised features, which makes it impossible to exercise categorical
handling, unseen categories, missing values or real-world drift.  This generator
produces a PaySim-style event stream with:

* ~8k customers, each with their own spending scale, home country and habits
* a diurnal transaction rhythm over a 180-day window
* fraud *episodes* (account takeover / card testing bursts) at ~0.4 % prevalence,
  a share of which are deliberately "stealthy" and resemble normal spend
* velocity / history features computed **causally** (only past events of the
  same customer are used), exactly as a real-time feature store would
* realistic missingness in optional fields

`--drift` produces a later "production" month with inflation, a new merchant
category and a channel-mix shift, used to exercise the drift monitor.

Usage:
    python -m src.generate_data                 # training window
    python -m src.generate_data --drift         # drifted production sample
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("generate_data")

CATEGORIES = ["grocery", "restaurant", "fuel", "utilities", "health", "online_retail",
              "electronics", "travel", "entertainment", "gaming", "jewelry"]
LEGIT_CAT_P = np.array([.24, .17, .12, .07, .06, .14, .05, .05, .06, .025, .015])
FRAUD_CAT_P = np.array([.03, .03, .03, .01, .01, .25, .22, .12, .05, .15, .10])
COUNTRIES = ["IN", "US", "GB", "AE", "SG", "DE"]
HOME_P = np.array([.55, .18, .10, .07, .05, .05])
FOREIGN_FRAUD = ["NG", "RU", "BR", "CN", "US", "GB", "AE"]
CHANNELS = ["pos", "online", "contactless", "atm"]
LEGIT_HOUR_P = np.array([1, .6, .4, .3, .3, .5, 1.5, 3, 5, 6, 6.5, 7, 7.5, 7, 6.5, 6.5,
                         7, 7.5, 8, 7.5, 6, 4.5, 3, 2], dtype=float)
FRAUD_HOUR_P = np.array([5, 6, 6, 5.5, 5, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3.5,
                         4, 4, 4.5, 5, 5], dtype=float)


def _channel_for(cat: np.ndarray, rng: np.random.Generator, online_bias: float = 0.0) -> np.ndarray:
    online_cats = {"online_retail", "gaming", "travel"}
    out = np.empty(len(cat), dtype=object)
    for i, c in enumerate(cat):
        if c in online_cats:
            p = np.array([.10, .80 + online_bias, .08, .02])
        elif c == "fuel":
            p = np.array([.55, .02 + online_bias, .38, .05])
        else:
            p = np.array([.45, .15 + online_bias, .35, .05])
        p = np.clip(p, 0.001, None)
        out[i] = rng.choice(CHANNELS, p=p / p.sum())
    return out


def _simulate(n_customers: int, n_days: int, start: str, seed: int, drift: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)

    # ---- customer profiles ------------------------------------------------ #
    cust = pd.DataFrame({
        "customer_id": [f"C{idx:06d}" for idx in range(n_customers)],
        "home_country": rng.choice(COUNTRIES, size=n_customers, p=HOME_P),
        "customer_age": rng.integers(18, 80, size=n_customers),
        "account_age_days": rng.gamma(2.0, 500, size=n_customers).astype(int) + 7,
        "spend_scale": rng.lognormal(3.4, 0.6, size=n_customers),
        "rate": rng.lognormal(np.log(0.18), 0.7, size=n_customers),
    })
    if drift:
        cust["spend_scale"] *= 1.18  # inflation / changing basket

    # ---- legitimate events ----------------------------------------------- #
    counts = rng.poisson(cust["rate"].to_numpy() * n_days)
    cidx = np.repeat(np.arange(n_customers), counts)
    n_legit = len(cidx)
    day = rng.integers(0, n_days, size=n_legit)
    hour = rng.choice(24, size=n_legit, p=LEGIT_HOUR_P / LEGIT_HOUR_P.sum())
    secs = day * 86400 + hour * 3600 + rng.integers(0, 3600, size=n_legit)
    cat_p = LEGIT_CAT_P.copy()
    cats = list(CATEGORIES)
    if drift:  # a new merchant vertical appears in production
        cats = cats + ["crypto_exchange"]
        cat_p = np.append(cat_p * 0.96, 0.04)
    cat = rng.choice(cats, size=n_legit, p=cat_p / cat_p.sum())
    cat_mult = {"grocery": 1.0, "restaurant": .8, "fuel": 1.1, "utilities": 1.6, "health": 1.3,
                "online_retail": 1.4, "electronics": 4.0, "travel": 5.0, "entertainment": .9,
                "gaming": .6, "jewelry": 6.0, "crypto_exchange": 3.0}
    amount = (cust["spend_scale"].to_numpy()[cidx]
              * np.vectorize(cat_mult.get)(cat)
              * rng.lognormal(0, 0.55, size=n_legit))
    home = cust["home_country"].to_numpy()[cidx]
    travelling = rng.random(n_legit) < 0.025
    country = np.where(travelling, rng.choice(COUNTRIES + ["FR", "TH"], size=n_legit), home)
    legit = pd.DataFrame({
        "cidx": cidx, "secs": secs, "merchant_category": cat, "amount": amount,
        "country": country,
        "distance_from_home_km": np.where(country != home, rng.gamma(2, 1500, n_legit),
                                          rng.gamma(1.2, 6, n_legit)),
        "channel": _channel_for(cat, rng, online_bias=0.12 if drift else 0.0),
        "is_fraud": 0,
    })

    # ---- fraud episodes --------------------------------------------------- #
    n_episodes = int(n_customers * n_days / 180 * 0.075)
    victims = rng.integers(0, n_customers, size=n_episodes)
    ep_start = rng.integers(0, n_days * 86400, size=n_episodes)
    stealth = rng.random(n_episodes) < 0.30          # mimics normal spend
    burst = np.where(stealth, 1, rng.integers(1, 6, size=n_episodes))
    rows = []
    for v, s0, k, st in zip(victims, ep_start, burst, stealth):
        h = rng.choice(24, p=(LEGIT_HOUR_P if st else FRAUD_HOUR_P) / (LEGIT_HOUR_P if st else FRAUD_HOUR_P).sum())
        base = (s0 // 86400) * 86400 + h * 3600
        offs = np.sort(rng.integers(0, 5400, size=k))
        for o in offs:
            c = rng.choice(CATEGORIES, p=LEGIT_CAT_P if st else FRAUD_CAT_P)
            hc = cust.at[v, "home_country"]
            foreign = (rng.random() < (0.06 if st else 0.45))
            ctry = rng.choice(FOREIGN_FRAUD) if foreign else hc
            amt = cust.at[v, "spend_scale"] * cat_mult[c] * rng.lognormal(0.9 if not st else 0.15, 0.7)
            if not st and rng.random() < 0.25:     # card-testing micro-charges
                amt = rng.uniform(0.5, 3.0)
            rows.append({
                "cidx": v, "secs": base + o, "merchant_category": c, "amount": amt,
                "country": ctry,
                "distance_from_home_km": rng.gamma(2, 1800) if foreign else rng.gamma(1.5, 25 if not st else 8),
                "channel": rng.choice(CHANNELS, p=[.30, .45, .20, .05] if st else [.08, .80, .07, .05]),
                "is_fraud": 1,
            })
    fraud = pd.DataFrame(rows)
    df = pd.concat([legit, fraud], ignore_index=True)
    df = df[df["secs"] < n_days * 86400]

    # ---- attach profile + derived fields --------------------------------- #
    prof = cust.iloc[df["cidx"].to_numpy()].reset_index(drop=True)
    df = df.reset_index(drop=True)
    df["customer_id"] = prof["customer_id"]
    df["home_country"] = prof["home_country"]
    df["customer_age"] = prof["customer_age"].astype(float)
    df["account_age_days"] = prof["account_age_days"] + df["secs"] // 86400
    df["timestamp"] = start_ts + pd.to_timedelta(df["secs"], unit="s")
    df["card_present"] = df["channel"].isin(["pos", "contactless", "atm"])
    n = len(df)
    dev = np.where(df["channel"].eq("online"),
                   rng.choice(["mobile", "desktop", "unknown"], size=n, p=[.62, .33, .05]),
                   "pos_terminal")
    fr = df["is_fraud"].to_numpy() == 1
    dev = np.where(fr & df["channel"].eq("online") & (rng.random(n) < 0.35), "unknown", dev)
    df["device_type"] = dev
    df["amount"] = df["amount"].round(2).clip(lower=0.5)

    # ---- causal per-customer history features ---------------------------- #
    df = df.sort_values(["customer_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    df["seconds_since_last_txn"] = df.groupby("customer_id")["secs"].diff()
    g = df.set_index("timestamp").groupby("customer_id", sort=False)
    # closed="left" => window strictly before the current event (no self-leakage)
    df["txn_count_1h"] = g["amount"].rolling("1h", closed="left").count().fillna(0).to_numpy()
    df["txn_count_24h"] = g["amount"].rolling("24h", closed="left").count().fillna(0).to_numpy()
    df["avg_amount_30d"] = g["amount"].rolling("30D", closed="left").mean().round(2).to_numpy()

    # ---- realistic missingness in optional fields ------------------------ #
    for col, rate in [("distance_from_home_km", .03), ("customer_age", .05)]:
        df.loc[rng.random(n) < rate, col] = np.nan
    df.loc[rng.random(n) < .02, "device_type"] = np.nan
    df["distance_from_home_km"] = df["distance_from_home_km"].round(1)

    # ---- small label noise (chargebacks never perfectly labelled) -------- #
    flip = (df["is_fraud"] == 0) & (rng.random(n) < 0.0003)
    df.loc[flip, "is_fraud"] = 1

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    prefix = "P" if drift else "T"
    df["transaction_id"] = [f"{prefix}{i:08d}" for i in range(len(df))]
    cols = [config.ID_COL, config.TIME_COL, "customer_id"] + config.RAW_NUMERIC \
        + config.RAW_CATEGORICAL + config.RAW_BOOLEAN + [config.TARGET]
    return df[cols]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drift", action="store_true", help="generate the drifted production month")
    ap.add_argument("--customers", type=int, default=8000)
    args = ap.parse_args()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.drift:
        df = _simulate(args.customers, 30, "2026-07-15", config.RANDOM_SEED + 1, drift=True)
        out = config.DRIFT_FILE
    else:
        df = _simulate(args.customers, config.N_DAYS, config.DATA_START, config.RANDOM_SEED, drift=False)
        out = config.RAW_FILE
    df.to_csv(out, index=False)
    log.info("wrote %s rows=%d fraud_rate=%.4f%%", out, len(df), 100 * df[config.TARGET].mean())


if __name__ == "__main__":
    main()
