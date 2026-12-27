/*
 * CSI diagnostic -- checks every API return code and dumps what we actually
 * get. If the CSI buffers look like ascending integers (1,0,3,2,5,4...) then
 * CSI is not really enabled and we are reading stale memory.
 */
#include <WiFi.h>
#include "esp_wifi.h"

#define WIFI_SSID   "YOUR_SSID"
#define WIFI_PASS   "YOUR_PASSWORD"

static uint32_t g_seq = 0;
static uint32_t g_cb_count = 0;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf) return;
  g_cb_count++;
  if (g_cb_count > 3) return;      // just the first few frames
  Serial.printf("SV,%lu,len=%u,fwi=%d,rssi=%d,ch=%u,sm=%u,cwb=%u,mcs=%u",
                (unsigned long)g_seq++, (unsigned)info->len,
                (int)info->first_word_invalid, (int)info->rx_ctrl.rssi,
                (unsigned)info->rx_ctrl.channel, (unsigned)info->rx_ctrl.smoothing,
                (unsigned)info->rx_ctrl.cwb, (unsigned)info->rx_ctrl.mcs);
  const int show = info->len < 24 ? info->len : 24;
  for (int i = 0; i < show; i++) Serial.printf(",%d", (int)info->buf[i]);
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("=== CSI diagnostic ===");

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(300);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(200);
  Serial.printf("wifi=%d ip=%s\n", (int)WiFi.status(),
                WiFi.localIP().toString().c_str());

  uint8_t prim = 0;
  wifi_second_chan_t sec;
  esp_wifi_get_channel(&prim, &sec);
  Serial.printf("ap channel=%u\n", (unsigned)prim);

  esp_err_t e;

  // Force HT20: the default is HT40, and a 40 MHz capture has a different
  // subcarrier count/layout than we assume.
  e = esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  Serial.printf("set_bandwidth(HT20): %d\n", (int)e);

  e = esp_wifi_set_promiscuous(true);
  Serial.printf("set_promiscuous: %d\n", (int)e);

  // with promiscuous already on, set_channel is expected to fail with -1;
  // that is fine because we are already tuned by the association.
  e = esp_wifi_set_channel(prim, WIFI_SECOND_CHAN_NONE);
  Serial.printf("set_channel(%u): %d (ok if already on it)\n", (unsigned)prim, (int)e);

  uint8_t cur = 0; wifi_second_chan_t csec;
  esp_wifi_get_channel(&cur, &csec);
  Serial.printf("now on channel %u\n", (unsigned)cur);

  e = esp_wifi_set_csi_rx_cb(&csi_cb, NULL);
  Serial.printf("set_csi_rx_cb: %d\n", (int)e);

  wifi_csi_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.lltf_en           = true;
  cfg.htltf_en          = true;
  cfg.stbc_htltf2_en    = true;
  cfg.ltf_merge_en      = true;
  cfg.channel_filter_en = false;
  cfg.manu_scale        = false;   // let the driver scale automatically
  cfg.shift             = 0;
  cfg.dump_ack_en       = false;
  e = esp_wifi_set_csi_config(&cfg);
  Serial.printf("set_csi_config: %d\n", (int)e);

  e = esp_wifi_set_csi(true);
  Serial.printf("set_csi(true): %d\n", (int)e);

  Serial.println("=== waiting for frames ===");
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 3000) {
    Serial.printf("# callbacks so far: %lu\n", (unsigned long)g_cb_count);
    last = millis();
  }
  delay(100);
}
