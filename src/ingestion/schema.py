"""Pydantic schemas and replay protection for water sensor ingestion."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class SensorReading(BaseModel):
    device_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    site_id: str = Field(..., min_length=2, max_length=64)
    timestamp: datetime
    seq: int = Field(..., ge=0)
    ph: Optional[float] = Field(None, ge=0.0, le=14.0)
    turbidity: Optional[float] = Field(None, ge=0.0, le=4000.0)
    tds: Optional[float] = Field(None, ge=0.0, le=20000.0)
    conductivity: Optional[float] = Field(None, ge=0.0, le=30000.0)
    temperature: Optional[float] = Field(None, ge=-5.0, le=60.0)
    dissolved_oxygen: Optional[float] = Field(None, ge=0.0, le=25.0)
    orp: Optional[float] = Field(None, ge=-1000.0, le=1500.0)
    is_synthetic: bool = True
    event_label: str = "normal"

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)


class ReplayProtector:
    """Rejects replayed or stale messages using monotonic sequence numbers and a time window."""

    def __init__(self, max_skew_seconds: int = 300) -> None:
        self.max_skew = timedelta(seconds=max_skew_seconds)
        self._last_seq: dict[str, int] = {}

    def validate(self, reading: SensorReading, now: Optional[datetime] = None) -> tuple[bool, str]:
        ref = now or datetime.now(timezone.utc)
        if reading.timestamp > ref + self.max_skew:
            return False, "timestamp_in_future"
        if reading.timestamp < ref - timedelta(days=30):
            return False, "timestamp_too_old"

        last = self._last_seq.get(reading.device_id)
        if last is not None and reading.seq <= last:
            return False, f"replay_detected: seq {reading.seq} <= last {last}"

        self._last_seq[reading.device_id] = reading.seq
        return True, "ok"
