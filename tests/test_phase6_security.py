"""Phase 6 tests: input validation, replay protection, and secret hygiene."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_security_rejects_bad_device_id_and_out_of_range_ph():
    bad_payload = {
        "device_id": "bad device; DROP TABLE",
        "site_id": "SITE_1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seq": 1,
        "ph": 19.5,  # invalid pH > 14
    }
    res = client.post("/readings", json=bad_payload)
    assert res.status_code == 422


def test_security_rejects_future_timestamp():
    future_payload = {
        "device_id": "sec-dev-01",
        "site_id": "SITE_1",
        "timestamp": (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
        "seq": 1,
        "ph": 7.0,
    }
    res = client.post("/readings", json=future_payload)
    assert res.status_code == 400
    assert "timestamp_in_future" in res.json()["detail"]
