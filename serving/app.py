"""FastAPI online fraud-scoring service.

Endpoints
    GET  /health          liveness + model status (used by load-balancer probes)
    GET  /metadata        model version, thresholds, validation metrics
    POST /predict         score one transaction
    POST /predict/batch   score up to 1000 transactions in one vectorised call

Reliability
    * The model is loaded once at start-up.  If loading fails the service still
      starts, reports ``status=degraded`` and scores with the heuristic rule.
    * Every model call is wrapped; an exception falls back to the rule for that
      request.  After 3 consecutive failures a circuit breaker routes traffic to
      the rule for 30 s before retrying the model (avoids hammering a broken model).
    * Fallback scores can only send a transaction to *review*, never auto-block.

Run:  uvicorn serving.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import BatchPrediction, BatchRequest, Health, Prediction, Transaction
from src import config
from src.baselines import RULE_THRESHOLD, rule_score

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}')
log = logging.getLogger("fraud_api")


# Trees extrapolate flat beyond the training range, so a value far outside it
# (e.g. 9,000 transactions in an hour) cannot raise the score.  Such rows are
# escalated to manual review by a guardrail rather than trusted to the model.
GUARDED = ["amount", "txn_count_1h", "txn_count_24h", "distance_from_home_km"]


class ModelService:
    FAIL_LIMIT = 3
    COOLDOWN_S = 30.0

    def __init__(self, model_path: Path, meta_path: Path):
        self.model = None
        self.meta: dict = {}
        self.version = "unavailable"
        self.threshold = RULE_THRESHOLD
        self.review_threshold = RULE_THRESHOLD
        self.known: dict[str, set] = {}
        self.guard: dict[str, float] = {}
        self.errors = 0
        self._consecutive = 0
        self._open_until = 0.0
        self._lock = threading.Lock()
        self.served = 0
        self.started = time.time()
        if os.getenv("FRAUD_FORCE_FALLBACK") == "1":
            log.warning(json.dumps("FRAUD_FORCE_FALLBACK=1 -> model not loaded"))
            return
        try:
            self.model = joblib.load(model_path)
            self.meta = json.loads(Path(meta_path).read_text())
            self.version = self.meta["model_version"]
            self.threshold = float(self.meta["decision_threshold"])
            self.review_threshold = float(self.meta["review_threshold"])
            ohe = self.model.named_steps["pre"].named_steps["columns"].named_transformers_["cat"].named_steps["onehot"]
            self.known = {c: set(cats) for c, cats in zip(config.MODEL_CATEGORICAL, ohe.categories_)}
            clip = self.model.named_steps["pre"].named_steps["columns"].named_transformers_["num"].named_steps["clip"]
            upper = dict(zip(config.MODEL_NUMERIC, clip.upper_))
            # risk-directional raw features: values far beyond anything seen in training
            self.guard = {c: float(upper[c]) * 2 for c in GUARDED}
            log.info(json.dumps(f"loaded model {self.version} thr={self.threshold:.4f}"))
        except Exception as exc:  # noqa: BLE001 - start degraded rather than crash-loop
            self.model = None
            log.error(json.dumps(f"model load failed, starting in fallback mode: {exc!r}"))

    # ------------------------------------------------------------------ #
    @property
    def circuit_open(self) -> bool:
        return time.time() < self._open_until

    def _warnings(self, df: pd.DataFrame) -> list[list[str]]:
        out = [[] for _ in range(len(df))]
        optional = ["customer_age", "distance_from_home_km", "avg_amount_30d", "txn_count_1h",
                    "device_type", "home_country"]
        for i, (_, row) in enumerate(df.iterrows()):
            miss = [c for c in optional if c not in row or pd.isna(row[c])]
            if miss:
                out[i].append("imputed:" + ",".join(miss))
            for col, cats in self.known.items():
                v = row.get(col)
                if isinstance(v, str) and v.strip().lower() not in cats:
                    out[i].append(f"unseen_category:{col}={v}")
            for col, limit in self.guard.items():
                v = row.get(col)
                if v is not None and not pd.isna(v) and v > limit:
                    out[i].append(f"out_of_training_range:{col}")
        return out

    def score(self, df: pd.DataFrame) -> tuple[np.ndarray, str]:
        if self.model is not None and not self.circuit_open:
            try:
                s = self.model.predict_proba(df)[:, 1]
                if not np.all(np.isfinite(s)):
                    raise ValueError("non-finite model output")
                with self._lock:
                    self._consecutive = 0
                return s, "model"
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.errors += 1
                    self._consecutive += 1
                    if self._consecutive >= self.FAIL_LIMIT:
                        self._open_until = time.time() + self.COOLDOWN_S
                        log.error(json.dumps("circuit breaker OPEN for 30s"))
                log.error(json.dumps(f"model scoring failed, using fallback: {exc!r}"))
        return rule_score(df), "fallback_rule"

    def predict(self, txns: list[Transaction]) -> list[Prediction]:
        df = pd.DataFrame([t.model_dump() for t in txns])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
        scores, source = self.score(df)
        warns = self._warnings(df)
        self.served += len(txns)
        preds = []
        for tid, s, w in zip(df["transaction_id"], scores, warns):
            if source == "model":
                thr = self.threshold
                decision = "block" if s >= thr else ("review" if s >= self.review_threshold else "approve")
                if decision == "approve" and any(x.startswith("out_of_training_range") for x in w):
                    decision = "review"  # guardrail escalation
            else:
                thr = RULE_THRESHOLD
                decision = "review" if s >= thr else "approve"   # fallback never auto-blocks
                w = w + ["fallback_rule_used"]
            preds.append(Prediction(transaction_id=tid, fraud_score=float(np.clip(s, 0, 1)),
                                    is_fraud=bool(s >= thr), decision=decision, threshold=thr,
                                    scoring_source=source, model_version=self.version, warnings=w))
        return preds


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = ModelService(Path(os.getenv("MODEL_PATH", config.MODEL_FILE)),
                                 Path(os.getenv("METADATA_PATH", config.METADATA_FILE)))
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan,
              description="Real-time card-transaction fraud scoring (LightGBM + rule fallback)")


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-process-time-ms"] = f"{ms:.2f}"
    if request.url.path != "/health":
        log.info(json.dumps({"rid": rid, "path": request.url.path, "status": response.status_code,
                             "latency_ms": round(ms, 2)}))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "error": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid payload", "errors": errors})


@app.get("/health", response_model=Health)
def health(request: Request) -> Health:
    svc: ModelService = request.app.state.svc
    degraded = svc.model is None or svc.circuit_open
    return Health(status="degraded" if degraded else "ok", model_loaded=svc.model is not None,
                  model_version=svc.version, fallback_active=degraded, circuit_open=svc.circuit_open,
                  uptime_s=round(time.time() - svc.started, 1), requests_served=svc.served,
                  model_errors=svc.errors)


@app.get("/metadata")
def metadata(request: Request) -> dict:
    svc: ModelService = request.app.state.svc
    keep = ["model_version", "trained_at_utc", "algorithm", "decision_threshold", "review_threshold",
            "validation_metrics", "cost_model"]
    return {k: svc.meta.get(k) for k in keep}


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction, request: Request) -> Prediction:
    return request.app.state.svc.predict([txn])[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(req: BatchRequest, request: Request) -> BatchPrediction:
    t0 = time.perf_counter()
    preds = request.app.state.svc.predict(req.transactions)
    return BatchPrediction(predictions=preds, n=len(preds), latency_ms=round((time.perf_counter() - t0) * 1000, 2))
