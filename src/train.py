"""Train baselines + the production LightGBM model and export artifacts.

Imbalance handling: class-weighted loss (``class_weight='balanced'`` for the
logistic baseline, ``scale_pos_weight`` for LightGBM) plus decision-threshold
selection on the validation set under an explicit business cost model.  No
oversampling is used: synthetic minority points distort the score distribution
and leak neighbour information across the temporal boundary.

Outputs (artifacts/):
    fraud_model.joblib        full sklearn Pipeline (features + preprocessing + LGBM)
    baseline_logreg.joblib    logistic-regression baseline Pipeline
    model_metadata.json       version, threshold(s), validation metrics, lineage
    reference_profile.json    training distribution profile for drift monitoring
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src import config
from src.baselines import RULE_THRESHOLD, rule_score
from src.data_pipeline import build_preprocessor, xy
from src.metrics import classification_report_dict, cost_optimal_threshold
from src.monitoring import build_reference_profile

log = logging.getLogger("train")

PARAM_GRID = [
    {"num_leaves": nl, "min_child_samples": mcs, "spw": spw}
    for spw in ("none", "sqrt", "balanced")
    for nl, mcs in ((15, 50), (31, 100), (63, 200))
]


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def fit_lgbm(pre_fitted, Xtr_t, ytr, Xva_t, yva, num_leaves, min_child_samples, spw_mode):
    ratio = (ytr == 0).sum() / (ytr == 1).sum()
    spw = {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "balanced": float(ratio)}[spw_mode]
    clf = lgb.LGBMClassifier(
        n_estimators=3000, learning_rate=0.03, num_leaves=num_leaves,
        min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=spw,
        random_state=config.RANDOM_SEED, n_jobs=2, verbose=-1,
        metric="average_precision",  # early-stop on PR-AUC, not (weight-distorted) log-loss
    )
    clf.fit(Xtr_t, ytr, eval_set=[(Xva_t, yva)],
            callbacks=[lgb.early_stopping(150, first_metric_only=True, verbose=False)])
    return clf, spw


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    train = pd.read_csv(config.SPLIT_DIR / "train.csv")
    val = pd.read_csv(config.SPLIT_DIR / "val.csv")
    Xtr, ytr = xy(train)
    Xva, yva = xy(val)
    log.info("train=%d (fraud %d)  val=%d (fraud %d)", len(ytr), ytr.sum(), len(yva), yva.sum())
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {"baselines": {}, "lgbm_search": []}

    # ---------------- baselines ------------------------------------------- #
    prior = float(ytr.mean())
    results["baselines"]["dummy_prior"] = {"val_pr_auc": prior}

    rs = rule_score(Xva)
    results["baselines"]["heuristic_rule"] = classification_report_dict(yva, rs, RULE_THRESHOLD, Xva["amount"])

    logreg = Pipeline([("pre", build_preprocessor(scale=True)),
                       ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))])
    logreg.fit(Xtr, ytr)                       # preprocessing fitted on TRAIN only
    lr_val = logreg.predict_proba(Xva)[:, 1]
    lr_thr, _, _ = cost_optimal_threshold(yva, lr_val, Xva["amount"])
    results["baselines"]["logreg_balanced"] = classification_report_dict(yva, lr_val, lr_thr, Xva["amount"])
    joblib.dump({"pipeline": logreg, "threshold": lr_thr}, config.BASELINE_FILE)
    log.info("logreg val PR-AUC=%.4f", results["baselines"]["logreg_balanced"]["pr_auc"])

    # ---------------- LightGBM search ------------------------------------- #
    pre = build_preprocessor(scale=False).fit(Xtr)   # fitted on TRAIN only
    Xtr_t, Xva_t = pre.transform(Xtr), pre.transform(Xva)
    best = None
    for p in PARAM_GRID:
        clf, spw = fit_lgbm(pre, Xtr_t, ytr, Xva_t, yva, p["num_leaves"], p["min_child_samples"], p["spw"])
        ap = average_precision_score(yva, clf.predict_proba(Xva_t)[:, 1])
        row = {**p, "scale_pos_weight": round(spw, 2), "best_iter": int(clf.best_iteration_ or clf.n_estimators),
               "val_pr_auc": round(float(ap), 4)}
        results["lgbm_search"].append(row)
        log.info("lgbm %s", row)
        if best is None or ap > best[0]:
            best = (ap, clf, row)
    _, best_clf, best_row = best
    model = Pipeline([("pre", pre), ("clf", best_clf)])

    va_score = model.predict_proba(Xva)[:, 1]
    thr, grid, costs = cost_optimal_threshold(yva, va_score, Xva["amount"])
    review_thr = float(min(thr, np.quantile(va_score, 0.99)))  # top-1% go to manual review
    val_report = classification_report_dict(yva, va_score, thr, Xva["amount"])
    results["lgbm_selected"] = {**best_row, **val_report}
    log.info("selected %s  val PR-AUC=%.4f thr=%.4f", best_row, val_report["pr_auc"], thr)

    # ---------------- persist --------------------------------------------- #
    joblib.dump(model, config.MODEL_FILE, compress=3)
    tr_scores = model.predict_proba(Xtr)[:, 1]
    config.REFERENCE_PROFILE_FILE.write_text(json.dumps(build_reference_profile(Xtr, tr_scores)))
    version = datetime.now(timezone.utc).strftime("fraud-lgbm-%Y%m%d-%H%M")
    meta = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": f"LightGBM (scale_pos_weight={best_row['scale_pos_weight']}) + cost-tuned threshold, sklearn Pipeline",
        "hyperparameters": best_row,
        "decision_threshold": thr,
        "review_threshold": review_thr,
        "fallback_rule_threshold": RULE_THRESHOLD,
        "train_fraud_prior": prior,
        "validation_metrics": val_report,
        "input_numeric": config.RAW_NUMERIC,
        "input_categorical": config.RAW_CATEGORICAL,
        "n_model_features": int(len(pre.get_feature_names_out())),
        "data_sha256_16": _file_sha(config.RAW_FILE),
        "cost_model": {"fp_cost_usd": config.FP_COST, "fn_cost": "transaction amount"},
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "lightgbm": lgb.__version__,
    }
    config.METADATA_FILE.write_text(json.dumps(meta, indent=2))
    np.savez(config.REPORT_DIR / "val_threshold_curve.npz", grid=grid, costs=costs)
    results["train_seconds"] = round(time.time() - t0, 1)
    (config.REPORT_DIR / "training_results.json").write_text(json.dumps(results, indent=2))
    log.info("artifacts written to %s in %.1fs", config.ARTIFACT_DIR, time.time() - t0)


if __name__ == "__main__":
    main()
