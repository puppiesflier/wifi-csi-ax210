/*
 * ESP32-S3 CSI collector -- WiFlow field-test stage 0.
 *
 * One ESP32-S3 acts as TX (just fires packets), another as RX (captures CSI).
 * Same sketch on both; flip ROLE.
 *
 * Output (CSV over USB serial, one line per CSI frame):
 *   seq,len,rssi,<len int8 real>,<len int8 imag>
 *
 * IMPORTANT: on a 20 MHz 1x1 link an ESP32-S3 reports ~52-56 LLTF subcarriers
 * (up to ~108-114 with HT-LTF). Whatever `len` says is your input dimension --
 * and it is NOT WiFlow's 540. Never silently pad it to 540.
 */
#include <WiFi.h>
#include "esp_wifi.h"

#define WIFI_CHANNEL        6
#define PKT_INTERVAL_US     5000      // 200 pkt/s target
#define ROLE_TX             1         // 1 = transmitter, 0 = receiver

static uint32_t g_seq = 0;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf) return;
  // info->len counts BYTES: 2 per subcarrier, laid out as (imag, real) pairs.
  // Do not treat buf[i] and buf[i+len] as separate real/imag spans -- that
  // reads past the buffer.
  const int nbytes = info->len;
  const int nsub = nbytes / 2;
  Serial.printf("%lu,%d,%d", (unsigned long)g_seq++, nsub, info->rx_ctrl.rssi);
  for (int k = 0; k < nsub; k++) {
    const int8_t imag = info->buf[2 * k];
    const int8_t real = info->buf[2 * k + 1];
    Serial.printf(",%d,%d", real, imag);
  }
  Serial.println();
}

void setup() {
  Serial.begin(921600);
  delay(1500);

  WiFi.mode(WIFI_MODE_STA);
  WiFi.disconnect();
  delay(100);
  // Raw 802.11 injection runs at a low default power; raise it so the receiver
  // actually sees a strong signal at short range.
  esp_wifi_set_max_tx_power(82);   // 20.5 dBm in 0.25 dBm units
  {
    int8_t pwr = 0;
    esp_wifi_get_max_tx_power(&pwr);
    Serial.printf("# TX power set to %d (0.25 dBm units)\n", (int)pwr);
  }
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);

  if (!ROLE_TX) {
    esp_wifi_set_csi_rx_cb(&csi_cb, NULL);
    wifi_csi_config_t cfg = {};
    cfg.lltf_en = true;
    cfg.htltf_en = true;
    cfg.stbc_htltf2_en = true;
    cfg.ltf_merge_en = true;
    cfg.channel_filter_en = false;
    cfg.manu_scale = false;
    esp_wifi_set_csi_config(&cfg);
    esp_wifi_set_csi(true);
  }

  Serial.printf("# READY role=%s channel=%d\n", ROLE_TX ? "TX" : "RX", WIFI_CHANNEL);
}

void loop() {
#if ROLE_TX
  // Bare 802.11 data frame. Addr1 is broadcast: the receiver runs in
  // promiscuous mode so it does not filter by destination, and a hard-coded
  // unicast MAC breaks as soon as the boards are swapped.
  static uint8_t frame[40] = {
    0x08, 0x00,             // Frame Control: plain data. 0x88 (QoS data) is
                            // rejected by this driver: "unsupport QoS frame type"
    0x00, 0x00,             // Duration
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,   // Addr1 = broadcast
    0x24, 0x0A, 0xC4, 0x00, 0x00, 0x00,   // Addr2 = our MAC
    0x24, 0x0A, 0xC4, 0x00, 0x00, 0x01,   // Addr3 = BSSID
    0x00, 0x00,             // Sequence Control
  };
  frame[24] = (uint8_t)(g_seq & 0xFF);
  frame[25] = (uint8_t)((g_seq >> 8) & 0xFF);
  frame[26] = (uint8_t)((g_seq >> 16) & 0xFF);
  frame[27] = (uint8_t)((g_seq >> 24) & 0xFF);
  g_seq++;
  esp_err_t rc = esp_wifi_80211_tx(WIFI_IF_STA, frame, sizeof(frame), false);
  // Diagnose the send path: count successes and failures, report once a second.
  static uint32_t ok = 0, err = 0, last = 0;
  static uint32_t t_last = 0;
  if (rc == ESP_OK) ok++; else err++;
  uint32_t now = millis();
  if (now - t_last >= 1000) {
    Serial.printf("# TX ok=%lu err=%lu (%.0f pkt/s)\n",
                  (unsigned long)ok, (unsigned long)err, (float)ok);
    Serial.printf("# last_rc=%d\n", (int)rc);
    ok = err = 0; t_last = now;
  }
  delayMicroseconds(PKT_INTERVAL_US);
#else
  delay(1000);
#endif
}
