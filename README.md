# AI-Powered Water Quality Monitoring and Contamination Prediction

> **Safety Notice:** Physical/chemical sensors (pH, turbidity, TDS/EC, temperature, DO, ORP) cannot directly detect bacteria, heavy metals, or pesticides. All risk scores and alerts are **risk indicators** to trigger lab testing, never proof that water is safe to drink.

## Structure
- `config/thresholds.yaml` — Drinking (BIS IS 10500:2012, WHO) & River (CPCB) thresholds
- `config/mosquitto.conf` — MQTT TLS + per-device auth (`allow_anonymous false`)
- `src/data/usgs_fetcher.py` — USGS Water Services fetcher with local cache & labeled synthetic fallback
- `src/simulator/simulator.py` — Event injector (`contamination_spike`, `gradual_pollution`, `sensor_drift`, `stuck_value`, `dropout`)
- `src/validation/validator.py` — Separates sensor faults from water quality events
- `src/models/baselines.py` & `src/models/ml_pipeline.py` — Rule, Z-score, Isolation Forest, Persistence, Gradient Boosting, MLP
- `src/api/main.py` & `src/dashboard/app.py` — FastAPI + Streamlit operator dashboard
- `firmware/esp32_water_node/esp32_water_node.ino` — ESP32 MQTT/TLS node with calibration & offline buffer

## Run Tests
```bash
python -m pytest -v
```
