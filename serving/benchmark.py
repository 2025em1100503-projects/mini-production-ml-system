"""Empirical latency / throughput profiling.

Starts the real API under uvicorn (separate process, 1 worker), then measures:
  1. sequential single-transaction /predict latency   (N requests, default 2000)
  2. concurrent /predict latency + throughput          (asyncio, C in-flight)
  3. /predict/batch latency for batch sizes 1..1000
  4. in-process model-only latency (no HTTP) to separate model vs. framework cost
  5. batch CLI throughput (rows/sec) on the full transaction file

Payloads are real held-out test transactions, not one repeated row.

    python -m serving.benchmark --n 2000 --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

import httpx
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"


def pct(a) -> dict:
    a = np.asarray(a)
    return {"n": int(len(a)), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def load_payloads(n: int) -> list[dict]:
    df = pd.read_csv(config.SPLIT_DIR / "test.csv").drop(columns=[config.TARGET])
    df = df.sample(n=min(n, len(df)), random_state=0)
    recs = json.loads(df.to_json(orient="records"))
    return recs


def start_server(workers: int = 1) -> subprocess.Popen:
    env = dict(os.environ, LOG_LEVEL="WARNING")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(PORT),
                             "--workers", str(workers), "--log-level", "warning", "--no-access-log"],
                            cwd=config.ROOT, env=env)
    for _ in range(100):
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


def sequential(payloads, client) -> tuple[list, list]:
    lat, server = [], []
    for p in payloads:
        t0 = time.perf_counter()
        r = client.post(f"{URL}/predict", json=p)
        lat.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
        server.append(float(r.headers["x-process-time-ms"]))
    return lat, server


async def concurrent(payloads, conc: int) -> tuple[list, float, int]:
    sem = asyncio.Semaphore(conc)
    lat, errors = [], 0
    async with httpx.AsyncClient(timeout=10) as c:
        async def one(p):
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await c.post(f"{URL}/predict", json=p)
                lat.append((time.perf_counter() - t0) * 1000)
                errors += r.status_code != 200
        t0 = time.perf_counter()
        await asyncio.gather(*(one(p) for p in payloads))
        wall = time.perf_counter() - t0
    return lat, len(payloads) / wall, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    payloads = load_payloads(args.n)
    res: dict = {"config": {"n_requests": len(payloads), "concurrency": args.concurrency,
                            "workers": 1, "cpu_count": os.cpu_count(), "python": sys.version.split()[0]}}

    proc = start_server()
    try:
        with httpx.Client(timeout=10) as client:
            for p in payloads[:50]:                       # warm-up
                client.post(f"{URL}/predict", json=p)
            lat, server = sequential(payloads, client)
            res["sequential_client"] = pct(lat)
            res["sequential_server"] = pct(server)
            res["sequential_rps"] = round(1000 / np.mean(lat), 1)
            print("sequential", res["sequential_client"])

            batch = {}
            for size in (1, 10, 100, 1000):
                body = {"transactions": payloads[:size]}
                ts = []
                for _ in range(max(5, 200 // size)):
                    t0 = time.perf_counter()
                    client.post(f"{URL}/predict/batch", json=body).raise_for_status()
                    ts.append((time.perf_counter() - t0) * 1000)
                batch[size] = {**pct(ts), "rows_per_s": round(float(size / (np.median(ts) / 1000)), 1)}
                print("batch", size, batch[size])
            res["batch_endpoint"] = batch
        c_lat, rps, errs = asyncio.run(concurrent(payloads, args.concurrency))
        res["concurrent"] = {**pct(c_lat), "throughput_rps": round(rps, 1), "errors": errs}
        print("concurrent", res["concurrent"])
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    # horizontal scaling check: same load against 2 uvicorn workers
    proc = start_server(workers=2)
    try:
        with httpx.Client(timeout=10) as client:
            for p in payloads[:100]:
                client.post(f"{URL}/predict", json=p)
        c_lat, rps, errs = asyncio.run(concurrent(payloads, args.concurrency))
        res["concurrent_2_workers"] = {**pct(c_lat), "throughput_rps": round(rps, 1), "errors": errs}
        print("concurrent_2_workers", res["concurrent_2_workers"])
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    # in-process model only
    model = joblib.load(config.MODEL_FILE)
    df = pd.DataFrame(payloads[:500])
    ts = []
    for i in range(len(df)):
        row = df.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_proba(row)
        ts.append((time.perf_counter() - t0) * 1000)
    res["model_only_single_row"] = pct(ts)

    # batch CLI throughput on the full file
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "serving.predict_batch", "--input", str(config.RAW_FILE),
                    "--output", str(config.REPORT_DIR / "batch_scores_full.csv")], cwd=config.ROOT,
                   check=True, capture_output=True)
    wall = time.perf_counter() - t0
    n_rows = sum(1 for _ in open(config.RAW_FILE)) - 1
    res["batch_cli"] = {"rows": n_rows, "wall_s_incl_startup": round(wall, 2),
                        "rows_per_s_incl_startup": round(n_rows / wall, 0)}
    print("batch_cli", res["batch_cli"])
    (config.REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))

    np.save(config.REPORT_DIR / "latency_sequential_ms.npy", np.asarray(lat))
    plot_latency(np.asarray(lat), res["sequential_client"])


def plot_latency(lat: np.ndarray, stats: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    hi = stats["p99_ms"] * 1.8
    ax.hist(np.clip(lat, None, hi), bins=np.linspace(lat.min() * 0.95, hi, 60), color="#257de0")
    for k, ls in (("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")):
        ax.axvline(stats[k], color="#191919", ls=ls, lw=1.1, label=f"{k[:3]} = {stats[k]:.1f} ms")
    ax.set(xlabel=f"End-to-end /predict latency (ms; values > {hi:.0f} ms binned at right edge)",
           ylabel="Requests", title=f"Sequential latency, {len(lat):,} real test transactions")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.savefig(config.FIG_DIR / "latency_hist.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
