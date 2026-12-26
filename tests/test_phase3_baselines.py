"""Phase 3 tests: sensor fault validation and baseline anomaly/forecast models."""

from src.data.usgs_fetcher import generate_synthetic_baseline
from src.models.baselines import (
    persistence_forecast_breach,
    rolling_zscore_anomaly,
    rule_threshold_breach,
)
from src.simulator.simulator import inject_labeled_events
from src.validation.validator import validate_readings


def test_validator_separates_faults():
    df = inject_labeled_events(generate_synthetic_baseline(n_steps=200, seed=5), seed=5)
    validated = validate_readings(df, stuck_window=5)
    assert "is_sensor_fault" in validated.columns
    assert "fault_reasons" in validated.columns

    # Stuck values and dropouts should be flagged as sensor faults
    stuck_rows = validated[validated["event_label"] == "stuck_value"]
    assert stuck_rows["is_sensor_fault"].any()

    dropout_rows = validated[validated["event_label"] == "dropout"]
    assert dropout_rows["is_sensor_fault"].all()


def test_baselines_detect_contamination_events():
    df = inject_labeled_events(generate_synthetic_baseline(n_steps=200, seed=5), seed=5)
    rules = rule_threshold_breach(df, use_case="drinking")
    zscore = rolling_zscore_anomaly(df, window=24, z_thresh=3.0)
    persist = persistence_forecast_breach(df, use_case="drinking")

    spike_idx = df["event_label"] == "contamination_spike"
    assert rules[spike_idx].any()
    assert zscore[spike_idx].any()
    assert (persist[spike_idx] == 1.0).any()
