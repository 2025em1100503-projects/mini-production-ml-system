"""Evaluate all models on the untouched temporal TEST split and produce figures.

Thresholds are never re-tuned on test: each model uses the operating point chosen
on validation during training.

Outputs: reports/metrics.json, reports/metrics_table.md, reports/figures/*.png
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from src import config  # noqa: E402
from src.baselines import RULE_THRESHOLD, rule_score  # noqa: E402
from src.data_pipeline import xy  # noqa: E402
from src.metrics import classification_report_dict  # noqa: E402

log = logging.getLogger("evaluate")

# reference categorical palette (fixed order), recessive greys for chrome
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(config.SPLIT_DIR / "test.csv")
    X, y = xy(test)
    amount = X["amount"].to_numpy()
    meta = json.loads(config.METADATA_FILE.read_text())
    model = joblib.load(config.MODEL_FILE)
    base = joblib.load(config.BASELINE_FILE)

    scores = {
        "Dummy (prior)": np.full(len(y), meta["train_fraud_prior"]),
        "Heuristic rule": rule_score(X),
        "LogReg (balanced)": base["pipeline"].predict_proba(X)[:, 1],
        "LightGBM": model.predict_proba(X)[:, 1],
    }
    thresholds = {"Dummy (prior)": 1.0, "Heuristic rule": RULE_THRESHOLD,
                  "LogReg (balanced)": base["threshold"], "LightGBM": meta["decision_threshold"]}
    results = {name: classification_report_dict(y, s, thresholds[name], amount) for name, s in scores.items()}
    results["Dummy (prior)"]["pr_auc"] = float(y.mean())  # AP of a constant = prevalence
    # bootstrap 95 % CI for PR-AUC (only ~220 positives -> metric is noisy)
    rng = np.random.default_rng(config.RANDOM_SEED)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(500)]
    for name in ("Heuristic rule", "LogReg (balanced)", "LightGBM"):
        vals = [average_precision_score(y[b], scores[name][b]) for b in boots]
        results[name]["pr_auc_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    cols = ["pr_auc", "roc_auc", "recall_at_p80", "precision", "recall", "f1", "f1_macro",
            "accuracy", "alert_rate_pct", "cost_saving_pct"]
    tbl = pd.DataFrame(results).T[cols].astype(float).round(4)
    (config.REPORT_DIR / "metrics_table.md").write_text(tbl.to_markdown())
    log.info("\n%s", tbl.to_string())

    # ---- 1. precision-recall curves --------------------------------------- #
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (name, s), col in zip([(k, v) for k, v in scores.items() if k != "Dummy (prior)"], C):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=col, lw=2, label=f"{name}  (PR-AUC {results[name]['pr_auc']:.3f})")
    ax.axhline(y.mean(), color=INK2, lw=1, ls="--", label=f"Random / prior  ({y.mean():.4f})")
    lg = results["LightGBM"]
    ax.scatter([lg["recall"]], [lg["precision"]], s=40, color=C[2], edgecolor="white", lw=1.5, zorder=5)
    ax.annotate("operating point", (lg["recall"], lg["precision"]), xytext=(-85, -4),
                textcoords="offset points", color=INK, fontsize=8)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-Recall curves (test split)")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.savefig(config.FIG_DIR / "pr_curves.png"); plt.close(fig)

    # ---- 2. cost vs threshold (validation) -------------------------------- #
    curve = np.load(config.REPORT_DIR / "val_threshold_curve.npz")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(curve["grid"], curve["costs"] / 1000, color=C[0], lw=2)
    t = meta["decision_threshold"]
    ax.axvline(t, color=INK2, lw=1, ls="--")
    ax.annotate(f"chosen threshold = {t:.3f}", (t, curve["costs"].min() / 1000), xytext=(-60, 95), ha="center",
                textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set(xscale="log", xlabel="Decision threshold on fraud score (log scale)",
           ylabel="Expected cost (USD '000)",
           title="Validation cost = $15 x FP + amount of missed fraud")
    fig.savefig(config.FIG_DIR / "cost_threshold.png"); plt.close(fig)

    # ---- 3. confusion matrix ---------------------------------------------- #
    cm = np.array([[lg["tn"], lg["fp"]], [lg["fn"], lg["tp"]]])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * norm[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else INK, fontsize=9)
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="LightGBM confusion matrix (test)")
    ax.grid(False)
    fig.savefig(config.FIG_DIR / "confusion_matrix.png"); plt.close(fig)

    # ---- 4. feature importance (gain) ------------------------------------- #
    clf = model.named_steps["clf"]
    names = model.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=names)
    imp = (imp / imp.sum()).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.barh(imp.index, imp.values, color=C[0], height=0.7)
    ax.set(xlabel="Share of total split gain", title="Top-15 LightGBM features (gain)")
    ax.grid(axis="y", visible=False)
    fig.savefig(config.FIG_DIR / "feature_importance.png"); plt.close(fig)
    (config.REPORT_DIR / "feature_importance.json").write_text(imp.sort_values(ascending=False).round(4).to_json())

    # ---- 5. score distribution by class ----------------------------------- #
    s = scores["LightGBM"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    bins = np.logspace(-6, 0, 50)
    ax.hist(s[y == 0], bins=bins, color=C[0], alpha=0.75, label="Legit", density=True)
    ax.hist(s[y == 1], bins=bins, color=C[1], alpha=0.75, label="Fraud", density=True)
    ax.axvline(t, color=INK2, ls="--", lw=1)
    ax.set(xscale="log", xlabel="LightGBM fraud score (log)", ylabel="Density",
           title="Score separation on test")
    ax.legend()
    fig.savefig(config.FIG_DIR / "score_distribution.png"); plt.close(fig)
    log.info("figures written to %s", config.FIG_DIR)


if __name__ == "__main__":
    main()
