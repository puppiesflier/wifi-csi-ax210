/*
 * ESP32-S3 CSI receiver with self-generated traffic.
 *
 * A phone hotspot alone is too idle to excite the channel: WiFi only produces
 * CSI while packets are actually flowing, so an idle AP gave us 2-3 fps.
 *
 * This sketch associates to the hotspot, then continuously fires small UDP
 * datagrams at the other boards on the same AP. That traffic is real 802.11
 * unicast, so every board sees a dense stream of frames -- and every frame
 * yields a CSI sample.
 *
 * All boards run this same sketch. Each one listens on UDP_PORT and sends to
 * every peer in PEERS.
 *
 * Serial output (one line per CSI frame):
 *   seq,nsub,rssi,real0,imag0,real1,imag1,...
 * Lines starting with '#' are status, not CSI.
 */
#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_wifi.h"

// WiFi credentials are injected at build time by the Makefile so the same
// source serves every deployment:
//   make flash WIFI_SSID=MyAP WIFI_PASS=secret
#ifndef WIFI_SSID
#define WIFI_SSID   "YOUR_SSID"
#endif
#ifndef WIFI_PASS
#define WIFI_PASS   "YOUR_PASSWORD"
#endif
#define UDP_PORT    5005
#define BURST_HZ    200          // packets per second per board
#define PAYLOAD     64
#define MAX_PEERS   8

// Peers are discovered at runtime (subnet probe + PONG). No IPs to hard-code,
// so boards can be swapped freely.
static IPAddress peers[MAX_PEERS];
static int n_peers = 0;

static WiFiUDP udp;
static uint32_t g_seq = 0;
static uint32_t g_sent = 0;
static uint32_t g_recv = 0;
static uint32_t g_csi = 0;

static void add_peer(IPAddress ip) {
  if (ip == WiFi.localIP()) return;
  for (int i = 0; i < n_peers; i++) if (peers[i] == ip) return;
  if (n_peers < MAX_PEERS) {
    peers[n_peers++] = ip;
    Serial.printf("# peer added: %s (%d total)\n", ip.toString().c_str(), n_peers);
  }
}

// The CSI callback runs in the WiFi task and must not do lengthy work. Printing
// ~500 characters per frame from inside it starves the driver, and the CSI
// buffer gets reused before we finish reading it -- which is how we ended up
// receiving the same placeholder bytes over and over. So the callback only
// copies one frame into a slot; the main loop does the printing.
struct CsiFrame {
  uint32_t seq;
  int16_t  rssi;
  uint16_t nsub;
  int8_t   buf[384];       // 192 subcarriers * 2 bytes, the 40 MHz maximum
};

static QueueHandle_t g_queue = NULL;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf || info->len < 2) return;
  g_csi++;
  CsiFrame f;
  f.seq  = g_seq++;
  f.rssi = info->rx_ctrl.rssi;
  f.nsub = info->len / 2;
  if (f.nsub > sizeof(f.buf) / 2) f.nsub = sizeof(f.buf) / 2;
  memcpy(f.buf, info->buf, f.nsub * 2);
  // drop the frame rather than block the WiFi task
  xQueueSend(g_queue, &f, 0);
}

// Phone hotspots usually drop inter-client broadcast, so peer discovery via
// "HELLO" broadcast does not work. Instead probe the /24 directly: send a tiny
// datagram to each host; whoever is a board answers with "PONG <ip>".
static void probe_subnet() {
  IPAddress me = WiFi.localIP();
  if (me[0] == 0) return;
  for (int host = 1; host < 255; host++) {
    if (host == me[3]) continue;
    IPAddress target(me[0], me[1], me[2], host);
    udp.beginPacket(target, UDP_PORT);
    udp.write((const uint8_t *)"PING", 4);
    udp.endPacket();
  }
}
void setup() {
  Serial.begin(921600);
  delay(1000);

  WiFi.mode(WIFI_STA);
  // Clear any state left over from a previous sketch, otherwise begin() can
  // silently fail to associate (observed: status stuck at 0.0.0.0).
  WiFi.disconnect(true);
  delay(500);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(200);
  }
  Serial.printf("# wifi=%d ip=%s rssi=%d\n",
                (int)WiFi.status(),
                WiFi.localIP().toString().c_str(),
                WiFi.RSSI());

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("# NOT CONNECTED -- CSI will be sparse");
  }

  udp.begin(UDP_PORT);
  g_queue = xQueueCreate(8, sizeof(CsiFrame));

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
  esp_err_t e_cfg = esp_wifi_set_csi_config(&cfg);
  esp_err_t e_en  = esp_wifi_set_csi(true);
  Serial.printf("# csi_config=%d csi_enable=%d\n", (int)e_cfg, (int)e_en);

  Serial.printf("# READY ch=%d port=%d\n", (int)prim, UDP_PORT);
}

void loop() {
  // ---- drain CSI frames and print them from this task, not the WiFi task ----
  if (g_queue) {
    CsiFrame f;
    while (xQueueReceive(g_queue, &f, 0) == pdTRUE) {
      Serial.printf("%lu,%d,%d", (unsigned long)f.seq, f.nsub, (int)f.rssi);
      for (int k = 0; k < f.nsub; k++) {
        const int8_t imag = f.buf[2 * k];
        const int8_t real = f.buf[2 * k + 1];
        Serial.printf(",%d,%d", real, imag);
      }
      Serial.println();
    }
  }

  // ---- receive: learn peer IPs and keep traffic bidirectional ----
  int sz = udp.parsePacket();
  if (sz > 0) {
    char buf[64] = {0};
    udp.read(buf, sizeof(buf) - 1);
    g_recv++;
    if (strncmp(buf, "PING", 4) == 0) {
      // someone scanning the subnet: answer so they learn our IP
      udp.beginPacket(udp.remoteIP(), UDP_PORT);
      udp.printf("PONG %s", WiFi.localIP().toString().c_str());
      udp.endPacket();
    } else if (strncmp(buf, "PONG ", 5) == 0) {
      IPAddress ip;
      if (ip.fromString(buf + 5)) add_peer(ip);
    }
  }

  // rescan periodically so late joiners are found
  static uint32_t t_scan = 0;
  if (millis() - t_scan >= 5000) { probe_subnet(); t_scan = millis(); }

  // ---- send a burst toward every known peer ----
  static uint32_t last_tx = 0;
  static uint8_t payload[PAYLOAD] = {0};
  uint32_t now = micros();
  if (now - last_tx >= (1000000UL / BURST_HZ)) {
    last_tx = now;
    payload[0] = (uint8_t)g_sent;
    for (int i = 0; i < n_peers; i++) {
      udp.beginPacket(peers[i], UDP_PORT);
      udp.write(payload, PAYLOAD);
      udp.endPacket();
    }
    g_sent++;
  }

  // ---- status once a second ----
  static uint32_t t_stat = 0;
  if (millis() - t_stat >= 1000) {
    Serial.printf("# csi=%lu sent=%lu recv=%lu peers=%d ip=%s\n",
                  (unsigned long)g_csi, (unsigned long)g_sent,
                  (unsigned long)g_recv, n_peers,
                  WiFi.localIP().toString().c_str());
    g_csi = g_sent = g_recv = 0;
    t_stat = millis();
  }
}
