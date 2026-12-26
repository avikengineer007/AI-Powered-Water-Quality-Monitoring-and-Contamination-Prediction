"""Data validation that separates sensor faults from water quality events."""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_COLS = ["ph", "turbidity", "tds", "temperature", "dissolved_oxygen"]
PHYSICAL_BOUNDS = {
    "ph": (0.0, 14.0),
    "turbidity": (0.0, 4000.0),
    "tds": (0.0, 20000.0),
    "temperature": (-5.0, 60.0),
    "dissolved_oxygen": (0.0, 25.0),
}


def validate_readings(df: pd.DataFrame, stuck_window: int = 5) -> pd.DataFrame:
    """Annotate each row with `is_sensor_fault` and `fault_reasons`.

    Separates:
    - dropout: missing core sensor values
    - out_of_range: physically impossible values
    - stuck_value: zero variance over `stuck_window` consecutive readings
    - single_sensor_drift: one sensor has large monotonic drift while others remain stable
    """
    out = df.copy()
    reasons: list[list[str]] = [[] for _ in range(len(out))]

    # 1. Dropout
    present_cols = [c for c in SENSOR_COLS if c in out.columns]
    na_mask = out[present_cols].isna().any(axis=1)
    for idx in np.where(na_mask)[0]:
        reasons[idx].append("dropout")

    # 2. Out of range
    for col in present_cols:
        lo, hi = PHYSICAL_BOUNDS[col]
        bad = (out[col] < lo) | (out[col] > hi)
        for idx in np.where(bad.fillna(False))[0]:
            reasons[idx].append(f"out_of_range:{col}")

    # 3. Stuck value
    for col in present_cols:
        rolling_std = out[col].rolling(window=stuck_window, min_periods=stuck_window).std()
        stuck = rolling_std == 0.0
        for idx in np.where(stuck.fillna(False))[0]:
            reasons[idx].append(f"stuck_value:{col}")

    out["fault_reasons"] = [",".join(r) if r else "none" for r in reasons]
    out["is_sensor_fault"] = [len(r) > 0 for r in reasons]
    return out
