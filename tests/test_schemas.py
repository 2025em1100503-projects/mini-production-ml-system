import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, Transaction


def test_valid_payload(payload):
    t = Transaction(**payload)
    assert t.amount == 899.0 and t.channel == "online"


def test_minimal_payload_only_required_fields():
    t = Transaction(transaction_id="x", timestamp="2026-06-01T10:00:00", amount=5,
                    merchant_category="grocery", channel="pos", country="IN")
    assert t.customer_age is None and t.device_type is None


@pytest.mark.parametrize("field,value", [
    ("amount", -1), ("amount", 0), ("amount", 5e9), ("amount", "abc"),
    ("timestamp", "not-a-date"), ("country", "INDIA"), ("channel", "fax"),
    ("customer_age", 500), ("txn_count_1h", -3), ("transaction_id", ""),
])
def test_rejects_impossible_values(payload, field, value):
    payload[field] = value
    with pytest.raises(ValidationError):
        Transaction(**payload)


@pytest.mark.parametrize("field", ["transaction_id", "timestamp", "amount", "merchant_category",
                                   "channel", "country"])
def test_rejects_missing_required(payload, field):
    payload.pop(field)
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_unknown_extra_fields_are_ignored(payload):
    payload["some_new_upstream_field"] = 123
    assert not hasattr(Transaction(**payload), "some_new_upstream_field")


def test_batch_limits(payload):
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[payload] * 1001)
