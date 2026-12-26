"""Phase 2 tests: USGS fetcher fallback, simulator event injection, schema & replay protection."""

from datetime import datetime, timezone

from src.data.usgs_fetcher import generate_synthetic_baseline
from src.ingestion.schema import ReplayProtector, SensorReading
from src.simulator.simulator import EVENT_TYPES, inject_labeled_events, replay_stream


def test_synthetic_baseline_and_event_injection():
    df = generate_synthetic_baseline(n_steps=200, seed=7)
    assert len(df) == 200
    assert df["is_synthetic"].all()

    injected = inject_labeled_events(df, seed=7)
    labels = set(injected["event_label"].unique())
    for ev in EVENT_TYPES:
        assert ev in labels, f"Missing event type: {ev}"


def test_replay_stream_and_schema_validation():
    df = inject_labeled_events(generate_synthetic_baseline(n_steps=150, seed=1))
    published = []
    payloads = replay_stream(df, device_id="sim-dev-01", publish_fn=published.append)
    assert len(payloads) == 150
    assert len(published) == 150

    protector = ReplayProtector(max_skew_seconds=3600)
    ref_time = datetime(2026, 1, 10, 0, 0, tzinfo=timezone.utc)

    r0 = SensorReading(**payloads[0])
    ok, reason = protector.validate(r0, now=ref_time)
    assert ok, reason

    # Replay same seq must fail
    ok_replay, reason_replay = protector.validate(r0, now=ref_time)
    assert not ok_replay
    assert "replay_detected" in reason_replay
