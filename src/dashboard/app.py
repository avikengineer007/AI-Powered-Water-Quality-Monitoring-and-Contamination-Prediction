"""Streamlit operator dashboard for Water Quality Monitoring & Contamination Prediction."""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Water Quality Risk Monitor", layout="wide")
st.title("AI-Powered Water Quality Monitoring & Contamination Prediction")

st.warning(
    "SAFETY NOTICE: Sensors (pH, turbidity, TDS/EC, temperature, DO, ORP) cannot detect bacteria, "
    "heavy metals, or pesticides. Risk scores trigger lab testing and are NEVER proof of potability."
)

try:
    readings = requests.get(f"{API_URL}/readings/latest?limit=100", timeout=5).json()
    alerts = requests.get(f"{API_URL}/alerts", timeout=5).json()
except Exception as exc:
    st.error(f"Could not reach API at {API_URL}: {exc}")
    st.stop()

if readings:
    df = pd.DataFrame(readings)
    if df["is_synthetic"].any():
        st.info("DATA LABEL: Includes SYNTHETIC / SIMULATED sensor readings.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Latest Risk Score", f"{df['risk_score'].iloc[-1]:.2f}")
    col2.metric("Sensor Faults (recent)", int(df["is_sensor_fault"].sum()))
    col3.metric("Open Alerts", sum(1 for a in alerts if not a["acknowledged"]))

    st.subheader("Live Sensor Readings")
    st.line_chart(df.set_index("timestamp")[["ph", "turbidity", "dissolved_oxygen"]])
else:
    st.info("No readings ingested yet.")

st.subheader("Alert History & Explanations")
for a in alerts:
    with st.expander(f"[{a['severity'].upper()}] {a['site_id']} - {a['reason']} (Synthetic: {a['is_synthetic']})"):
        st.json(a["explanation"])
        if not a["acknowledged"]:
            if st.button("Acknowledge", key=a["alert_id"]):
                requests.post(f"{API_URL}/alerts/{a['alert_id']}/ack", timeout=5)
                st.rerun()
