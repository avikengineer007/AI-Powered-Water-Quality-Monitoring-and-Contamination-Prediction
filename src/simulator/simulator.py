"""Simulator that replays baseline water quality data and injects labeled events."""

from __future__ import annotations

import json
from typing import Callable, Optional

import numpy as np
import pandas as pd

EVENT_TYPES = (
    "contamination_spike",
    "gradual_pollution",
    "sensor_drift",
    "stuck_value",
    "dropout",
)


def inject_labeled_events(df: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Inject labeled water events and sensor faults into a baseline DataFrame.

    Every modified row is marked `is_synthetic = True` and given an `event_label`.
    """
    out = df.copy().reset_index(drop=True)
    out["event_label"] = "normal"
    n = len(out)
    if n < 120:
        return out

    rng = np.random.default_rng(seed)

    # 1. Contamination spike (sharp turbidity + TDS rise, DO drop)
    s1 = int(n * 0.15)
    out.loc[s1 : s1 + 6, "turbidity"] = out.loc[s1 : s1 + 6, "turbidity"] + rng.uniform(15.0, 30.0, 7)
    out.loc[s1 : s1 + 6, "tds"] = out.loc[s1 : s1 + 6, "tds"] + rng.uniform(400.0, 700.0, 7)
    out.loc[s1 : s1 + 6, "dissolved_oxygen"] = np.clip(
        out.loc[s1 : s1 + 6, "dissolved_oxygen"] - 2.5, 0.5, 20.0
    )
    out.loc[s1 : s1 + 6, "event_label"] = "contamination_spike"

    # 2. Gradual pollution (slowly rising turbidity & TDS, falling DO)
    s2 = int(n * 0.35)
    ramp = np.linspace(0.0, 1.0, 24)
    out.loc[s2 : s2 + 23, "turbidity"] = out.loc[s2 : s2 + 23, "turbidity"] + ramp * 12.0
    out.loc[s2 : s2 + 23, "tds"] = out.loc[s2 : s2 + 23, "tds"] + ramp * 500.0
    out.loc[s2 : s2 + 23, "dissolved_oxygen"] = np.clip(
        out.loc[s2 : s2 + 23, "dissolved_oxygen"] - ramp * 2.2, 0.5, 20.0
    )
    out.loc[s2 : s2 + 23, "event_label"] = "gradual_pollution"

    # 3. Sensor drift (pH drifts upward monotonically while other sensors stay normal)
    s3 = int(n * 0.55)
    out.loc[s3 : s3 + 19, "ph"] = out.loc[s3 : s3 + 19, "ph"] + np.linspace(0.1, 1.8, 20)
    out.loc[s3 : s3 + 19, "event_label"] = "sensor_drift"

    # 4. Stuck value (turbidity frozen at exact constant)
    s4 = int(n * 0.72)
    out.loc[s4 : s4 + 11, "turbidity"] = 3.141
    out.loc[s4 : s4 + 11, "event_label"] = "stuck_value"

    # 5. Dropout (NaN values)
    s5 = int(n * 0.88)
    out.loc[s5 : s5 + 5, ["ph", "turbidity", "dissolved_oxygen"]] = np.nan
    out.loc[s5 : s5 + 5, "event_label"] = "dropout"

    out["is_synthetic"] = True
    return out


def replay_stream(
    df: pd.DataFrame,
    device_id: str = "sim-esp32-01",
    publish_fn: Optional[Callable[[str], None]] = None,
) -> list[dict]:
    """Convert DataFrame rows to MQTT-compatible JSON payloads."""
    payloads = []
    for seq, (_, row) in enumerate(df.iterrows()):
        msg = {
            "device_id": device_id,
            "site_id": str(row.get("site_id", "SYNTH_SITE_01")),
            "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
            "seq": seq,
            "ph": None if pd.isna(row.get("ph")) else float(row["ph"]),
            "turbidity": None if pd.isna(row.get("turbidity")) else float(row["turbidity"]),
            "tds": None if pd.isna(row.get("tds")) else float(row["tds"]),
            "conductivity": None if pd.isna(row.get("conductivity")) else float(row["conductivity"]),
            "temperature": None if pd.isna(row.get("temperature")) else float(row["temperature"]),
            "dissolved_oxygen": None
            if pd.isna(row.get("dissolved_oxygen"))
            else float(row["dissolved_oxygen"]),
            "orp": None if pd.isna(row.get("orp")) else float(row["orp"]),
            "is_synthetic": bool(row.get("is_synthetic", True)),
            "event_label": str(row.get("event_label", "normal")),
        }
        if publish_fn is not None:
            publish_fn(json.dumps(msg))
        payloads.append(msg)
    return payloads
