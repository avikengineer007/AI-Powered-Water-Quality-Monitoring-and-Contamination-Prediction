"""Alert manager with severity levels, deduplication, and operator acknowledgement."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4


@dataclass
class Alert:
    alert_id: str
    site_id: str
    device_id: str
    severity: str  # "info" | "warning" | "critical"
    reason: str
    explanation: dict[str, float]
    is_synthetic: bool
    created_at: datetime
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None


class AlertManager:
    def __init__(self, dedup_minutes: int = 30) -> None:
        self.dedup_window = timedelta(minutes=dedup_minutes)
        self.alerts: list[Alert] = []
        self._last_fired: dict[tuple[str, str], datetime] = {}

    def maybe_create_alert(
        self,
        site_id: str,
        device_id: str,
        severity: str,
        reason: str,
        explanation: dict[str, float],
        is_synthetic: bool,
        now: Optional[datetime] = None,
    ) -> Optional[Alert]:
        ts = now or datetime.now(timezone.utc)
        key = (site_id, reason)
        last = self._last_fired.get(key)
        if last is not None and (ts - last) < self.dedup_window:
            return None

        alert = Alert(
            alert_id=str(uuid4())[:8],
            site_id=site_id,
            device_id=device_id,
            severity=severity,
            reason=reason,
            explanation=explanation,
            is_synthetic=is_synthetic,
            created_at=ts,
        )
        self.alerts.append(alert)
        self._last_fired[key] = ts
        return alert

    def acknowledge(self, alert_id: str, operator: str = "operator") -> bool:
        for a in self.alerts:
            if a.alert_id == alert_id:
                a.acknowledged = True
                a.acknowledged_by = operator
                a.acknowledged_at = datetime.now(timezone.utc)
                return True
        return False
