/*
 * Minimal CSI dump -- prints raw buffer bytes so we can see what the driver
 * actually hands us. No assumptions about layout.
 *
 * Output per frame:
 *   RAW,<seq>,<len>,<first_word_invalid>,<rssi>,<channel>,<b0>,<b1>,...
 */
#include <WiFi.h>
#include "esp_wifi.h"

#define WIFI_SSID   "YOUR_SSID"
#define WIFI_PASS   "YOUR_PASSWORD"

static uint32_t g_seq = 0;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf) return;
  // Dump only the first 16 bytes and the reported len so the serial line stays
  // short enough to survive high frame rates.
  Serial.printf("RAW,%lu,%u,%d,%d,%u",
                (unsigned long)g_seq++,
                (unsigned)info->len,
                (int)info->first_word_invalid,
                (int)info->rx_ctrl.rssi,
                (unsigned)info->rx_ctrl.channel);
  const int show = info->len < 16 ? info->len : 16;
  for (int i = 0; i < show; i++) Serial.printf(",%d", (int)info->buf[i]);
  Serial.println();
}

void setup() {
  Serial.begin(921600);
  delay(1000);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(300);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(200);
  Serial.printf("# ip=%s\n", WiFi.localIP().toString().c_str());

  uint8_t prim = 0;
  wifi_second_chan_t sec;
  esp_wifi_get_channel(&prim, &sec);

  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(prim, WIFI_SECOND_CHAN_NONE);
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
  Serial.printf("# READY ch=%u\n", (unsigned)prim);
}

void loop() { delay(1000); }
