"""FastAPI backend for water quality ingestion, risk scoring, and alert management."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.alerts.manager import AlertManager
from src.ingestion.schema import ReplayProtector, SensorReading
from src.models.baselines import rule_threshold_breach
from src.validation.validator import validate_readings

SAFETY_DISCLAIMER = (
    "RISK INDICATOR ONLY: Physical/chemical sensors (pH, turbidity, TDS/EC, temperature, DO, ORP) "
    "cannot directly detect bacteria, heavy metals, or pesticides. Outputs trigger lab testing and "
    "must NEVER be treated as proof that water is safe to drink."
)

app = FastAPI(title="Water Quality Monitoring & Contamination Prediction API", version="0.1.0")
replay_protector = ReplayProtector(max_skew_seconds=3600)
alert_manager = AlertManager(dedup_minutes=30)
readings_store: list[dict] = []


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "disclaimer": SAFETY_DISCLAIMER}


@app.post("/readings")
def ingest_reading(reading: SensorReading) -> dict:
    ok, reason = replay_protector.validate(reading, now=datetime.now(timezone.utc))
    if not ok:
        raise HTTPException(status_code=400, detail=reason)

    row = reading.model_dump()
    df = pd.DataFrame([row])
    validated = validate_readings(df, stuck_window=5)
    is_fault = bool(validated["is_sensor_fault"].iloc[0])
    breach = bool(rule_threshold_breach(df, use_case="drinking").iloc[0])

    risk_score = 0.0 if is_fault else (0.85 if breach else 0.1)
    row["is_sensor_fault"] = is_fault
    row["risk_score"] = risk_score
    readings_store.append(row)

    created_alert = None
    if not is_fault and breach:
        created_alert = alert_manager.maybe_create_alert(
            site_id=reading.site_id,
            device_id=reading.device_id,
            severity="critical",
            reason="threshold_breach",
            explanation={"turbidity": reading.turbidity or 0.0, "tds": reading.tds or 0.0},
            is_synthetic=reading.is_synthetic,
        )

    return {
        "accepted": True,
        "is_sensor_fault": is_fault,
        "risk_score": risk_score,
        "alert_id": created_alert.alert_id if created_alert else None,
        "is_synthetic": reading.is_synthetic,
    }


@app.get("/readings/latest")
def get_latest_readings(limit: int = 50) -> list[dict]:
    return readings_store[-limit:]


@app.get("/alerts")
def list_alerts() -> list[dict]:
    return [
        {
            "alert_id": a.alert_id,
            "site_id": a.site_id,
            "device_id": a.device_id,
            "severity": a.severity,
            "reason": a.reason,
            "explanation": a.explanation,
            "is_synthetic": a.is_synthetic,
            "acknowledged": a.acknowledged,
            "created_at": a.created_at.isoformat(),
        }
        for a in alert_manager.alerts
    ]


@app.post("/alerts/{alert_id}/ack")
def acknowledge_alert(alert_id: str, operator: str = "operator") -> dict:
    if not alert_manager.acknowledge(alert_id, operator=operator):
        raise HTTPException(status_code=404, detail="alert_not_found")
    return {"acknowledged": True, "alert_id": alert_id}
