# Mini Production ML System: Real-Time Card Fraud Detection

**BITS Pilani WILP · ML Model Engineering · Assignment (Option B)**
Kurien Ommen · 2025em1100503

An end-to-end fraud-scoring system covering leak-free data preparation, a class-imbalance-aware
LightGBM model, serialized pipelines, a FastAPI service with schema validation and rule-based fallback,
a batch scoring CLI, latency/throughput profiling and PSI/KS drift monitoring.

| Test-set result (temporal hold-out, 49,089 txns, 0.45 % fraud) | Value |
|---|---|
| PR-AUC (LightGBM) | **0.790** (95 % CI 0.739–0.839) vs 0.688 logistic, 0.261 rule, 0.0045 prior |
| Precision / Recall at cost-optimal threshold | 0.757 / 0.760 |
| Fraud-loss cost reduction vs. no model | 77.2 % |
| `/predict` latency, 1 worker (p50 / p95 / p99) | 9.9 / 13.1 / 15.5 ms |
| Batch CLI throughput | ≈ 49,000 rows/s |

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.txt         # pinned dependencies
├── run_all.sh               # one-command reproduction of every number in the report
├── Dockerfile               # optional container for the API
├── data/                    # generated datasets (git-ignored, deterministic)
├── artifacts/               # fraud_model.joblib, baseline_logreg.joblib,
│                            # model_metadata.json, reference_profile.json
├── src/
│   ├── config.py            # schema, split cut-offs, cost model
│   ├── generate_data.py     # seeded transaction-stream generator (+ drifted month)
│   ├── data_pipeline.py     # ingestion, validation, temporal split, preprocessing
│   ├── features.py          # row-wise feature engineering, QuantileClipper
│   ├── baselines.py         # interpretable rule (also the API fallback)
│   ├── train.py             # baselines, LightGBM search, threshold tuning, export
│   ├── evaluate.py          # test metrics, bootstrap CIs, figures
│   ├── metrics.py           # PR-AUC, Recall@P, cost, threshold search
│   └── monitoring.py        # PSI / KS drift report against training profile
├── serving/
│   ├── app.py               # FastAPI service (/health, /metadata, /predict, /predict/batch)
│   ├── schemas.py           # Pydantic request/response contracts
│   ├── predict_batch.py     # batch scoring CLI
│   ├── benchmark.py         # p50/p95/p99 latency + throughput profiling
│   └── robustness.py        # edge-case matrix (missing, unseen, outliers, malformed, failures)
├── tests/                   # 36 pytest tests: schemas, API, fallback, leakage, parity
└── reports/                 # metrics.json, benchmark.json, drift_report.json, figures/
```

## Quick start

Requires Python 3.12+ (developed and tested on 3.13).

```bash
git clone https://github.com/2025em1100503-projects/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

./run_all.sh            # data -> split -> train -> evaluate -> tests -> robustness -> drift -> benchmark
```

Or run each stage on its own:

```bash
python -m src.generate_data            # data/transactions.csv (328k rows, 180 days)
python -m src.generate_data --drift    # data/transactions_production_drift.csv
python -m src.data_pipeline            # data/splits/{train,val,test}.csv
python -m src.train                    # artifacts/*
python -m src.evaluate                 # reports/metrics.json + figures
python -m pytest -q                    # unit tests
```

## Online scoring API

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
# interactive docs: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "transaction_id": "T12345678", "timestamp": "2026-06-10T02:14:00", "amount": 899.0,
  "merchant_category": "electronics", "channel": "online", "country": "NG",
  "home_country": "IN", "card_present": false, "device_type": "unknown",
  "distance_from_home_km": 7600, "txn_count_1h": 3, "txn_count_24h": 5,
  "avg_amount_30d": 42.5, "seconds_since_last_txn": 240 }'
```

```json
{"transaction_id":"T12345678","fraud_score":0.986,"is_fraud":true,"decision":"block",
 "threshold":0.1303,"scoring_source":"model","model_version":"fraud-lgbm-...","warnings":[]}
```

A malformed payload returns `422` with field-level errors:

```bash
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"transaction_id":"x","timestamp":"2026-06-10T02:14:00","amount":-5,
       "merchant_category":"grocery","channel":"fax","country":"IN"}'
# {"detail":"invalid payload","errors":[{"field":"amount","error":"Input should be greater than 0"},
#                                       {"field":"channel","error":"Input should be 'pos', 'online', ..."}]}
```

Decisions are `approve` (below the review threshold), `review` (top ~1 % of scores, or out-of-range inputs)
and `block` (at or above the cost-optimal threshold). Fallback-rule scores can only route to `review`.

**Degraded-mode demo:** `FRAUD_FORCE_FALLBACK=1 uvicorn serving.app:app` starts the service without the model.
`/health` then reports `degraded` and every response carries `"scoring_source":"fallback_rule"`.

## Batch scoring

```bash
python -m serving.predict_batch --input data/splits/test.csv --output reports/batch_scores_test.csv
# ... done: in=49089 scored=49089 rejected=0 time=0.9s throughput≈55000 rows/s
```

## Profiling, robustness and drift

```bash
python -m serving.benchmark --n 2000 --concurrency 8   # reports/benchmark.json, figures/latency_hist.png
LOG_LEVEL=WARNING python -m serving.robustness         # reports/robustness.json
python -m src.monitoring                               # reports/drift_report.json, figures/drift_psi.png
```

## Docker (optional)

```bash
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## Notes

* **Data.** A seeded, PaySim-style generator (`src/generate_data.py`) is used instead of the PCA-anonymised
  Kaggle set, so categorical handling, unseen categories, missing values and real drift can all be exercised.
  `run_all.sh` regenerates the same data byte-for-byte.
* **Leakage.** The split is strictly by time. History features use `closed="left"` windows, and every
  stateful transformer is fitted on the training partition inside a single serialized `Pipeline`.
* **Reproducibility.** Fixed seeds throughout. `model_metadata.json` records the data hash, library versions,
  hyperparameters, thresholds and validation metrics.
