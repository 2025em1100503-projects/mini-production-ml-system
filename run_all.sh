#!/usr/bin/env bash
# Reproduce the full pipeline end-to-end (≈5-6 min on a 2-vCPU laptop).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore

echo "== 1. generate data";            python -m src.generate_data
python -m src.generate_data --drift
echo "== 2. leak-free temporal split"; python -m src.data_pipeline
echo "== 3. train + export artifacts"; python -m src.train
echo "== 4. evaluate on test";         python -m src.evaluate
echo "== 5. unit tests";               python -m pytest -q
echo "== 6. robustness matrix";        LOG_LEVEL=WARNING python -m serving.robustness
echo "== 7. drift monitoring";         python -m src.monitoring
echo "== 8. latency benchmark";        python -m serving.benchmark --n 2000 --concurrency 8
echo "done. see reports/ and reports/figures/"
