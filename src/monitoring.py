"""Drift monitoring: PSI + two-sample KS against a training reference profile.

At training time we persist ``artifacts/reference_profile.json`` (decile bin edges,
category frequencies, a numeric sample for KS and the score distribution).  In
production a scheduled job scores a window of logged requests against it.

Alert policy (per feature)
    PSI < 0.10              -> OK
    0.10 <= PSI < 0.25      -> WARN   (investigate)
    PSI >= 0.25             -> ALERT  (page owner; candidate for retraining)
    KS p-value < 0.01 *and* KS statistic > 0.1 -> flagged as significant shift
Retraining trigger: >= 3 ALERT features, or score-PSI >= 0.25, or the weekly
label-lagged PR-AUC falling > 20 % below the validation PR-AUC.

Usage:
    python -m src.monitoring                        # test split + drifted month
    python -m src.monitoring --current some.csv
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config
from src.features import engineer_features

log = logging.getLogger("monitoring")

MONITORED_NUMERIC = ["amount", "distance_from_home_km", "txn_count_1h", "txn_count_24h",
                     "avg_amount_30d", "amount_to_avg_ratio", "hour", "customer_age",
                     "seconds_since_last_txn"]
MONITORED_CATEGORICAL = ["merchant_category", "channel", "device_type", "country"]
EPS = 1e-4


def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p = np.clip(ref_p, EPS, None); cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def _num_hist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = values[~np.isnan(values)]
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return counts / max(counts.sum(), 1)


def build_reference_profile(raw_train: pd.DataFrame, scores: np.ndarray, seed: int = 0) -> dict:
    f = engineer_features(raw_train)
    rng = np.random.default_rng(seed)
    prof = {"numeric": {}, "categorical": {}, "n_rows": int(len(f))}
    for c in MONITORED_NUMERIC:
        v = f[c].to_numpy(dtype=float)
        edges = np.unique(np.nanquantile(v, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        sample = rng.choice(v[~np.isnan(v)], size=min(5000, int((~np.isnan(v)).sum())), replace=False)
        prof["numeric"][c] = {
            "edges": [float(e) if np.isfinite(e) else (None if e > 0 else None) for e in edges],
            "edges_raw": edges.tolist(),
            "props": _num_hist(v, edges).tolist(),
            "missing_rate": float(np.isnan(v).mean()),
            "mean": float(np.nanmean(v)),
            "sample": np.round(sample, 4).tolist(),
        }
    for c in MONITORED_CATEGORICAL:
        prof["categorical"][c] = f[c].fillna("missing").value_counts(normalize=True).to_dict()
    s_edges = np.unique(np.quantile(scores, np.linspace(0, 1, 11)))
    s_edges[0], s_edges[-1] = -np.inf, np.inf
    prof["score"] = {"edges_raw": s_edges.tolist(), "props": _num_hist(scores, s_edges).tolist(),
                     "mean": float(np.mean(scores))}
    for c in prof["numeric"].values():
        c.pop("edges")
    return prof


def _level(psi: float) -> str:
    return "OK" if psi < 0.10 else ("WARN" if psi < 0.25 else "ALERT")


def drift_report(profile: dict, raw_current: pd.DataFrame, scores: np.ndarray | None = None) -> dict:
    f = engineer_features(raw_current)
    rows = []
    for c, ref in profile["numeric"].items():
        edges = np.array(ref["edges_raw"], dtype=float)
        v = f[c].to_numpy(dtype=float)
        psi = _psi(np.array(ref["props"]), _num_hist(v, edges))
        ks = ks_2samp(np.array(ref["sample"]), v[~np.isnan(v)])
        rows.append({"feature": c, "type": "numeric", "psi": round(psi, 4),
                     "ks_stat": round(float(ks.statistic), 4), "ks_pvalue": float(ks.pvalue),
                     "ref_mean": round(ref["mean"], 3), "cur_mean": round(float(np.nanmean(v)), 3),
                     "missing_ref": round(ref["missing_rate"], 4),
                     "missing_cur": round(float(np.isnan(v).mean()), 4),
                     "level": _level(psi),
                     "ks_significant": bool(ks.pvalue < 0.01 and ks.statistic > 0.1)})
    for c, ref in profile["categorical"].items():
        cur = f[c].fillna("missing").value_counts(normalize=True).to_dict()
        cats = sorted(set(ref) | set(cur))
        psi = _psi(np.array([ref.get(k, 0) for k in cats]), np.array([cur.get(k, 0) for k in cats]))
        unseen = sorted(set(cur) - set(ref))
        rows.append({"feature": c, "type": "categorical", "psi": round(psi, 4),
                     "unseen_categories": unseen,
                     "unseen_share": round(float(sum(cur[k] for k in unseen)), 4),
                     "level": _level(psi)})
    out = {"n_rows": int(len(f)), "features": rows}
    if scores is not None:
        e = np.array(profile["score"]["edges_raw"], dtype=float)
        sp = _psi(np.array(profile["score"]["props"]), _num_hist(np.asarray(scores, float), e))
        out["score_psi"] = round(sp, 4)
        out["score_level"] = _level(sp)
        out["score_mean_ref"] = round(profile["score"]["mean"], 5)
        out["score_mean_cur"] = round(float(np.mean(scores)), 5)
    n_alert = sum(r["level"] == "ALERT" for r in rows)
    out["n_alert"] = n_alert
    out["n_warn"] = sum(r["level"] == "WARN" for r in rows)
    out["retrain_recommended"] = bool(n_alert >= 3 or out.get("score_level") == "ALERT")
    return out


def _plot(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"test": "Test split (no drift)", "transactions_production_drift": "Production month (organic drift)",
             "simulated_upstream_bug": "Broken upstream feed"}
    colors = ["#257de0", "#f47230", "#00b894"]
    feats = [r["feature"] for r in next(iter(results.values()))["features"]] + ["model score"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    h = 0.26
    y = np.arange(len(feats))
    for k, (key, col) in enumerate(zip([k for k in names if k in results], colors)):
        vals = [r["psi"] for r in results[key]["features"]] + [results[key].get("score_psi", 0)]
        ax.barh(y + (k - 1) * h, np.maximum(vals, 1e-4), height=h * 0.9, color=col, label=names[key])
    for t, lab in ((0.10, "warn 0.10"), (0.25, "alert 0.25")):
        ax.axvline(t, color="#191919", ls="--" if t == 0.25 else ":", lw=1)
        ax.text(t * (1.08 if t == 0.25 else 0.92), -0.9, lab, fontsize=7, ha="left" if t == 0.25 else "right",
                va="center", color="#191919")
    ax.set_yticks(y, feats)
    ax.set(xscale="log", xlabel="Population Stability Index vs. training (log scale)",
           title="Feature & score drift by scenario")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_ylim(len(feats) - 0.5, -1.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=7, frameon=False)
    fig.savefig(config.FIG_DIR / "drift_psi.png", dpi=200, bbox_inches="tight")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path, nargs="*",
                    default=[config.SPLIT_DIR / "test.csv", config.DRIFT_FILE])
    args = ap.parse_args()
    profile = json.loads(config.REFERENCE_PROFILE_FILE.read_text())
    model = joblib.load(config.MODEL_FILE)
    frames = {path.stem: pd.read_csv(path) for path in args.current}
    # failure-mode scenario: a broken upstream feed (units change + dropped field)
    bug = pd.read_csv(config.SPLIT_DIR / "test.csv")
    bug["amount"] = bug["amount"] * 100                       # cents instead of dollars
    bug["distance_from_home_km"] = bug["distance_from_home_km"] * 0.621  # miles instead of km
    bug.loc[bug.sample(frac=0.4, random_state=0).index, "device_type"] = np.nan
    frames["simulated_upstream_bug"] = bug
    results = {}
    for name, df in frames.items():
        scores = model.predict_proba(df)[:, 1]
        rep = drift_report(profile, df, scores)
        results[name] = rep
        log.info("%s: rows=%d alerts=%d warns=%d score_psi=%s retrain=%s", name, rep["n_rows"],
                 rep["n_alert"], rep["n_warn"], rep.get("score_psi"), rep["retrain_recommended"])
        for r in rep["features"]:
            if r["level"] != "OK":
                log.info("   %-24s psi=%.3f %s", r["feature"], r["psi"], r["level"])
    _plot(results)
    out = config.REPORT_DIR / "drift_report.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
