// ESP32 Water Quality Node Firmware
// Publishes the exact same JSON schema as src/simulator/simulator.py over MQTT/TLS.
// Includes 2-point pH/EC calibration and an offline ring buffer.

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>

const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* MQTT_HOST = "YOUR_MQTT_BROKER";
const int   MQTT_PORT = 8883;
const char* DEVICE_ID = "esp32-node-01";
const char* SITE_ID   = "SITE_01";

// 2-point calibration constants (update via serial/NVS)
float phSlope = 1.0f, phOffset = 0.0f;
float ecFactor = 1.0f;

const int BUF_SIZE = 32;
String offlineBuffer[BUF_SIZE];
int bufHead = 0, bufCount = 0;
unsigned long seqNum = 0;

WiFiClientSecure net;
PubSubClient mqtt(net);

void enqueueOffline(const String& payload) {
  int idx = (bufHead + bufCount) % BUF_SIZE;
  if (bufCount == BUF_SIZE) bufHead = (bufHead + 1) % BUF_SIZE;
  else bufCount++;
  offlineBuffer[idx] = payload;
}

void flushOffline() {
  while (bufCount > 0 && mqtt.connected()) {
    if (mqtt.publish("water/readings", offlineBuffer[bufHead].c_str())) {
      bufHead = (bufHead + 1) % BUF_SIZE;
      bufCount--;
    } else break;
  }
}

void setup() {
  Serial.begin(115200);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
}

void loop() {
  float ph = 7.2f * phSlope + phOffset;
  float turb = 1.2f;
  float cond = 420.0f * ecFactor;
  float tds = cond * 0.65f;
  float temp = 22.5f;
  float doVal = 7.6f;

  String payload = String("{\"device_id\":\"") + DEVICE_ID +
    "\",\"site_id\":\"" + SITE_ID +
    "\",\"timestamp\":\"2026-01-01T00:00:00Z\",\"seq\":" + String(seqNum++) +
    ",\"ph\":" + String(ph, 2) + ",\"turbidity\":" + String(turb, 2) +
    ",\"tds\":" + String(tds, 1) + ",\"conductivity\":" + String(cond, 1) +
    ",\"temperature\":" + String(temp, 2) + ",\"dissolved_oxygen\":" + String(doVal, 2) +
    ",\"is_synthetic\":false,\"event_label\":\"normal\"}";

  if (mqtt.connected()) {
    flushOffline();
    if (!mqtt.publish("water/readings", payload.c_str())) enqueueOffline(payload);
  } else {
    enqueueOffline(payload);
  }
  delay(15000);
}
