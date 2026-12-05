"""Batch scoring CLI: vectorised inference over an unseen CSV file.

    python -m serving.predict_batch --input data/splits/test.csv \
        --output reports/batch_scores.csv [--chunksize 50000]

* validates required columns and drops/logs rows with impossible values
* scores in chunks (bounded memory) with the same serialized Pipeline as the API
* falls back to the heuristic rule for a chunk if the model raises
* writes transaction_id, fraud_score, is_fraud, decision, scoring_source, model_version
* logs rows/sec throughput and exits non-zero on fatal errors
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.baselines import RULE_THRESHOLD, rule_score

log = logging.getLogger("predict_batch")
REQUIRED = ["transaction_id", "timestamp", "amount", "merchant_category", "channel", "country"]


def validate(chunk: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    amount = pd.to_numeric(chunk["amount"], errors="coerce")
    ts = pd.to_datetime(chunk["timestamp"], errors="coerce", format="mixed")
    ok = amount.gt(0) & amount.le(1_000_000) & ts.notna() & chunk["transaction_id"].notna()
    return chunk[ok], int((~ok).sum())


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=config.MODEL_FILE)
    ap.add_argument("--metadata", type=Path, default=config.METADATA_FILE)
    ap.add_argument("--chunksize", type=int, default=50_000)
    args = ap.parse_args(argv)

    try:
        model = joblib.load(args.model)
        meta = json.loads(args.metadata.read_text())
        thr, rthr, version = meta["decision_threshold"], meta["review_threshold"], meta["model_version"]
    except Exception as exc:  # noqa: BLE001
        log.error("could not load model (%r); scoring with fallback rule", exc)
        model, thr, rthr, version = None, RULE_THRESHOLD, RULE_THRESHOLD, "unavailable"

    head = pd.read_csv(args.input, nrows=0).columns
    missing = [c for c in REQUIRED if c not in head]
    if missing:
        log.error("input missing required columns %s", missing)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_in = n_out = n_bad = 0
    for i, chunk in enumerate(pd.read_csv(args.input, chunksize=args.chunksize)):
        n_in += len(chunk)
        chunk, bad = validate(chunk)
        n_bad += bad
        source = "model"
        try:
            if model is None:
                raise RuntimeError("no model")
            s = model.predict_proba(chunk)[:, 1]
            decision = np.where(s >= thr, "block", np.where(s >= rthr, "review", "approve"))
            flag = s >= thr
        except Exception as exc:  # noqa: BLE001
            log.warning("chunk %d: model failed (%r) -> fallback rule", i, exc)
            s, source = rule_score(chunk), "fallback_rule"
            flag = s >= RULE_THRESHOLD
            decision = np.where(flag, "review", "approve")
        out = pd.DataFrame({"transaction_id": chunk["transaction_id"].to_numpy(),
                            "fraud_score": np.round(s, 6), "is_fraud": flag.astype(int),
                            "decision": decision, "scoring_source": source, "model_version": version})
        out.to_csv(args.output, mode="w" if i == 0 else "a", header=(i == 0), index=False)
        n_out += len(out)
        log.info("chunk %d scored %d rows (%d rejected)", i, len(out), bad)

    dt = time.perf_counter() - t0
    log.info("done: in=%d scored=%d rejected=%d time=%.2fs throughput=%.0f rows/s -> %s",
             n_in, n_out, n_bad, dt, n_out / dt if dt else 0, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
