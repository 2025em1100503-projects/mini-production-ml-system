import copy

import pytest
from fastapi.testclient import TestClient

VALID = {
    "transaction_id": "T-TEST-1", "timestamp": "2026-06-10T02:14:00", "customer_id": "C000123",
    "amount": 899.0, "merchant_category": "electronics", "channel": "online", "country": "NG",
    "home_country": "IN", "card_present": False, "device_type": "unknown", "customer_age": 34,
    "account_age_days": 420, "distance_from_home_km": 7600.0, "txn_count_1h": 3,
    "txn_count_24h": 5, "avg_amount_30d": 42.5, "seconds_since_last_txn": 240,
}


@pytest.fixture
def payload():
    return copy.deepcopy(VALID)


@pytest.fixture(scope="module")
def client():
    from serving.app import app
    with TestClient(app) as c:
        yield c
