"""Phase 5 tests: FastAPI ingestion, alert deduplication, and acknowledgement."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_api_ingest_alert_and_ack():
    r = client.get("/health")
    assert r.status_code == 200
    assert "RISK INDICATOR ONLY" in r.json()["disclaimer"]

    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {
        "device_id": "test-esp32-01",
        "site_id": "SITE_TEST",
        "timestamp": now_iso,
        "seq": 1,
        "ph": 7.2,
        "turbidity": 25.0,  # breaches drinking threshold (1.0 NTU)
        "tds": 300.0,
        "conductivity": 460.0,
        "temperature": 21.0,
        "dissolved_oxygen": 7.5,
        "is_synthetic": True,
        "event_label": "contamination_spike",
    }
    res = client.post("/readings", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["accepted"] is True
    assert data["alert_id"] is not None

    # Second reading within dedup window should not create a duplicate alert
    payload["seq"] = 2
    res2 = client.post("/readings", json=payload)
    assert res2.status_code == 200
    assert res2.json()["alert_id"] is None

    # Acknowledge alert
    ack = client.post(f"/alerts/{data['alert_id']}/ack")
    assert ack.status_code == 200
    assert ack.json()["acknowledged"] is True
