"""Rule-based thresholds, rolling Z-score anomaly detector, and persistence forecast baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_thresholds(use_case: str = "drinking", config_path: str | Path = "config/thresholds.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["use_cases"][use_case]["parameters"]


def rule_threshold_breach(df: pd.DataFrame, use_case: str = "drinking") -> pd.Series:
    """Return boolean Series indicating whether any parameter breaches configured thresholds."""
    params = load_thresholds(use_case=use_case)
    breach = pd.Series(False, index=df.index)
    for col, bounds in params.items():
        if col not in df.columns:
            continue
        if "min" in bounds:
            breach = breach | (df[col] < bounds["min"])
        if "max" in bounds:
            breach = breach | (df[col] > bounds["max"])
    return breach.fillna(False)


def rolling_zscore_anomaly(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    window: int = 24,
    z_thresh: float = 3.0,
) -> pd.Series:
    """Return boolean Series where any sensor's rolling Z-score exceeds `z_thresh`."""
    cols = cols or ["ph", "turbidity", "tds", "dissolved_oxygen"]
    anomaly = pd.Series(False, index=df.index)
    for col in cols:
        if col not in df.columns:
            continue
        mean = df[col].rolling(window=window, min_periods=max(4, window // 4)).mean()
        std = df[col].rolling(window=window, min_periods=max(4, window // 4)).std().replace(0, np.nan)
        z = ((df[col] - mean) / std).abs()
        anomaly = anomaly | (z > z_thresh)
    return anomaly.fillna(False)


def persistence_forecast_breach(df: pd.DataFrame, use_case: str = "drinking") -> pd.Series:
    """Persistence baseline: predicts a breach in the next N hours iff currently breaching."""
    return rule_threshold_breach(df, use_case=use_case).astype(float)
