"""Metric helpers shared by training, evaluation and tests."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from src import config


def recall_at_precision(y, score, min_precision: float = 0.8) -> float:
    p, r, _ = precision_recall_curve(y, score)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def business_cost(y, pred, amount) -> float:
    y, pred, amount = map(np.asarray, (y, pred, amount))
    fp = ((pred == 1) & (y == 0)).sum() * config.FP_COST
    fn = (amount * ((pred == 0) & (y == 1))).sum() * config.FN_COST_FACTOR
    return float(fp + fn)


def cost_optimal_threshold(y, score, amount, grid=None) -> tuple[float, np.ndarray, np.ndarray]:
    grid = np.unique(np.quantile(score, np.linspace(0.90, 0.99995, 600))) if grid is None else grid
    costs = np.array([business_cost(y, (score >= t).astype(int), amount) for t in grid])
    return float(grid[costs.argmin()]), grid, costs


def classification_report_dict(y, score, threshold, amount) -> dict:
    pred = (np.asarray(score) >= threshold).astype(int)
    no_model_cost = float(np.asarray(amount)[np.asarray(y) == 1].sum())
    cost = business_cost(y, pred, amount)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_p80": recall_at_precision(y, score, 0.8),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "alert_rate_pct": float(100 * pred.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "cost_usd": cost,
        "no_model_cost_usd": no_model_cost,
        "cost_saving_pct": float(100 * (1 - cost / no_model_cost)) if no_model_cost else 0.0,
    }
