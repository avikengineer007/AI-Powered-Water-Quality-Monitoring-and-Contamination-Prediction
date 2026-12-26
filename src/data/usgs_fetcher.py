"""USGS Water Services fetcher with local caching and clearly labeled synthetic fallback."""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"
PARAM_MAP = {
    "00400": "ph",
    "00095": "conductivity",
    "00300": "dissolved_oxygen",
    "00010": "temperature",
    "63680": "turbidity",
}


def fetch_usgs_iv(
    site_id: str = "01646500",
    period: str = "P7D",
    cache_dir: Path | str = "data/raw",
    timeout: int = 10,
) -> tuple[pd.DataFrame, bool]:
    """Fetch USGS instantaneous values; returns (df, is_synthetic).

    If network is unavailable, loads from cache if present, otherwise generates
    a clearly labeled synthetic baseline dataset (is_synthetic=True).
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cached_file = cache_path / f"usgs_{site_id}_{period}.parquet"

    params = ",".join(PARAM_MAP.keys())
    url = f"{USGS_IV_URL}?format=json&sites={site_id}&parameterCd={params}&period={period}"

    try:
        req = urllib.request.urlopen(url, timeout=timeout)
        payload = json.loads(req.read().decode("utf-8"))
        df = _parse_usgs_json(payload, site_id)
        if not df.empty:
            df["is_synthetic"] = False
            df.to_parquet(cached_file, index=False)
            return df, False
    except Exception:
        pass

    if cached_file.exists():
        df = pd.read_parquet(cached_file)
        return df, bool(df["is_synthetic"].iloc[0]) if "is_synthetic" in df.columns else False

    df = generate_synthetic_baseline(site_id=site_id, n_steps=672)  # 7 days @ 15-min
    return df, True


def _parse_usgs_json(payload: dict, site_id: str) -> pd.DataFrame:
    series_list = payload.get("value", {}).get("timeSeries", [])
    frames = []
    for ts in series_list:
        code = ts["variable"]["variableCode"][0]["value"]
        col = PARAM_MAP.get(code)
        if not col:
            continue
        vals = ts["values"][0]["value"]
        rows = [
            {"timestamp": pd.to_datetime(v["dateTime"], utc=True), col: float(v["value"])}
            for v in vals
            if v["value"] not in ("-999999", "", None)
        ]
        if rows:
            frames.append(pd.DataFrame(rows).set_index("timestamp"))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, axis=1).sort_index().reset_index()
    df["site_id"] = site_id
    if "conductivity" in df.columns:
        df["tds"] = df["conductivity"] * 0.65
    return df


def generate_synthetic_baseline(
    site_id: str = "SYNTH_SITE_01",
    n_steps: int = 672,
    freq: str = "15min",
    seed: int = 42,
    start_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """Generate a realistic diurnal river/water-quality baseline (explicitly labeled synthetic)."""
    rng = np.random.default_rng(seed)
    start = start_time or datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    timestamps = pd.date_range(start=start, periods=n_steps, freq=freq, tz="UTC")
    hours = np.arange(n_steps) * (15.0 / 60.0)
    diurnal = np.sin(2 * np.pi * hours / 24.0)

    temperature = 20.0 + 2.5 * diurnal + rng.normal(0, 0.2, n_steps)
    ph = 7.3 + 0.15 * diurnal + rng.normal(0, 0.05, n_steps)
    conductivity = 420.0 + 15.0 * np.cos(2 * np.pi * hours / 24.0) + rng.normal(0, 5.0, n_steps)
    tds = conductivity * 0.65
    dissolved_oxygen = 7.8 + 0.6 * diurnal - 0.1 * (temperature - 20.0) + rng.normal(0, 0.15, n_steps)
    turbidity = np.clip(2.0 + 0.3 * np.abs(diurnal) + rng.exponential(0.3, n_steps), 0.2, 15.0)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "site_id": site_id,
            "ph": np.round(ph, 3),
            "turbidity": np.round(turbidity, 3),
            "conductivity": np.round(conductivity, 2),
            "tds": np.round(tds, 2),
            "temperature": np.round(temperature, 2),
            "dissolved_oxygen": np.round(dissolved_oxygen, 3),
            "orp": np.round(350.0 + rng.normal(0, 8.0, n_steps), 1),
            "is_synthetic": True,
        }
    )
