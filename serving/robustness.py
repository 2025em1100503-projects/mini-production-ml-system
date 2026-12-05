"""Edge-case robustness matrix for the inference service.

Sends crafted payloads (missing values, unseen categories, extreme outliers,
malformed input, model failure) through the API in-process and records how each
is handled.  Output: reports/robustness.json (+ printed table).

    python -m serving.robustness
"""
from __future__ import annotations

import copy
import json

from fastapi.testclient import TestClient

from serving.app import app
from src import config

BASE = {
    "transaction_id": "R-1", "timestamp": "2026-06-12T14:05:00", "customer_id": "C000777",
    "amount": 64.0, "merchant_category": "restaurant", "channel": "pos", "country": "IN",
    "home_country": "IN", "card_present": True, "device_type": "pos_terminal", "customer_age": 41,
    "account_age_days": 1200, "distance_from_home_km": 3.2, "txn_count_1h": 0, "txn_count_24h": 2,
    "avg_amount_30d": 55.0, "seconds_since_last_txn": 30000,
}


def case(name, category, mutate=None, raw=None):
    p = copy.deepcopy(BASE)
    if mutate:
        mutate(p)
    return {"name": name, "category": category, "payload": p, "raw": raw}


def drop(*keys):
    return lambda p: [p.pop(k) for k in keys]


def setv(**kw):
    return lambda p: p.update(kw)


CASES = [
    case("Clean low-risk transaction", "reference"),
    case("All optional fields missing", "missing values",
         drop("customer_id", "home_country", "card_present", "device_type", "customer_age",
              "account_age_days", "distance_from_home_km", "txn_count_1h", "txn_count_24h",
              "avg_amount_30d", "seconds_since_last_txn")),
    case("Explicit nulls in optional fields", "missing values",
         setv(customer_age=None, device_type=None, avg_amount_30d=None)),
    case("Unseen merchant category 'crypto_exchange'", "unseen category", setv(merchant_category="crypto_exchange")),
    case("Unseen country 'ZZ' + unseen device 'smartwatch'", "unseen category", setv(country="ZZ", device_type="smartwatch")),
    case("Mixed-case / padded category ' Restaurant '", "unseen category", setv(merchant_category=" Restaurant ")),
    case("Extreme amount 999,999 (within hard limit)", "outlier", setv(amount=999_999.0)),
    case("Extreme velocity: 9,000 txns in 1h", "outlier", setv(txn_count_1h=9000, txn_count_24h=9000)),
    case("Max distance 25,000 km", "outlier", setv(distance_from_home_km=25_000)),
    case("Amount 5e9 (beyond hard limit)", "malformed", setv(amount=5e9)),
    case("Negative amount", "malformed", setv(amount=-20)),
    case("Amount as string 'abc'", "malformed", setv(amount="abc")),
    case("Invalid timestamp", "malformed", setv(timestamp="31/31/2026 25:99")),
    case("Unknown channel enum 'fax'", "malformed", setv(channel="fax")),
    case("Missing required field 'amount'", "malformed", drop("amount")),
    case("Country code 'INDIA'", "malformed", setv(country="INDIA")),
    case("Body is not JSON", "malformed", raw=b"{amount: 12,"),
    case("Empty JSON object", "malformed", raw=b"{}"),
]


def main() -> None:
    rows = []
    with TestClient(app) as c:
        for cs in CASES:
            if cs["raw"] is not None:
                r = c.post("/predict", content=cs["raw"], headers={"content-type": "application/json"})
            else:
                r = c.post("/predict", json=cs["payload"])
            body = r.json()
            if r.status_code == 200:
                outcome = f"scored {body['fraud_score']:.4f} -> {body['decision']} [{body['scoring_source']}]"
                notes = "; ".join(body["warnings"])[:90]
            else:
                outcome = f"rejected ({len(body.get('errors', []))} field error(s))"
                notes = "; ".join(f"{e['field']}: {e['error']}" for e in body.get("errors", []))[:90]
            rows.append({"case": cs["name"], "category": cs["category"], "http": r.status_code,
                         "outcome": outcome, "notes": notes})

        # simulated model failure -> fallback
        svc = c.app.state.svc
        good = svc.model

        class Broken:
            def predict_proba(self, X):
                raise MemoryError("simulated OOM in model")

        svc.model = Broken()
        p = copy.deepcopy(BASE); p.update(country="NG", channel="online", card_present=False,
                                          txn_count_1h=4, amount=900, merchant_category="electronics")
        r = c.post("/predict", json=p); body = r.json()
        rows.append({"case": "Model raises at inference (simulated OOM)", "category": "model failure",
                     "http": r.status_code,
                     "outcome": f"scored {body['fraud_score']:.2f} -> {body['decision']} [{body['scoring_source']}]",
                     "notes": "rule fallback; never auto-blocks"})
        for _ in range(3):
            c.post("/predict", json=p)
        h = c.get("/health").json()
        rows.append({"case": "3 consecutive model failures", "category": "model failure", "http": 200,
                     "outcome": f"/health status={h['status']}, circuit_open={h['circuit_open']}",
                     "notes": "traffic routed to rule for 30 s cool-down"})
        svc.model, svc._open_until = good, 0.0

    for r in rows:
        print(f"{r['http']}  {r['case'][:48]:<48} {r['outcome']}")
    (config.REPORT_DIR / "robustness.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
