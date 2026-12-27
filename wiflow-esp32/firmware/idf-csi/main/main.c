/*
 * Minimal CSI sanity check under ESP-IDF (not Arduino).
 *
 * Purpose: find out whether the "buffer full of 0,1,2,3..." we saw under the
 * Arduino core is an Arduino problem or a driver/hardware problem. This does
 * the absolute minimum: connect, enable CSI, print the first N bytes of a few
 * frames.
 */
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_netif_types.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include "lwip/sockets.h"

static const char *TAG = "csi";
static EventGroupHandle_t s_wifi_events;
#define WIFI_CONNECTED_BIT BIT0

static int s_frames = 0;
static uint32_t g_seq = 0;

// Emit one frame as CSV: seq,nsub,rssi,real0,imag0,real1,imag1,...
// Building the line by hand and writing it once is ~50x faster than calling
// printf() per number: 129 formatted calls per frame capped us at 0.8 fps.
static char s_line[1400];

// Minimal integer formatter, kept because printf() per number was far too
// slow for the CSI callback.
//
// This used to assume 0..999 only: it emitted at most three digits and never
// handled four. The sequence counter is uint32 and keeps climbing for as long
// as the board is powered, so after 999 frames every digit was written one
// place off and the line turned into garbage ("G82,64,-66,...", ".11,64,...").
// The host rejects any line whose width is not exactly 3 + 2*64 fields, so
// those frames were silently dropped -- which is why the motion-energy trace
// sat flat and frame rate fell apart after the rig had been running a while.
// Handle the full int range.
static inline char *put_int(char *p, int v)
{
    char tmp[12];
    int n = 0;
    unsigned u;

    if (v < 0) { *p++ = '-'; u = (unsigned)(-(long)v); }
    else       { u = (unsigned)v; }

    do { tmp[n++] = (char)('0' + u % 10); u /= 10; } while (u);
    while (n) *p++ = tmp[--n];
    return p;
}

// Number of subcarriers every frame is trimmed/fitted to. The host-side model
// needs a fixed width, and 64 is the LLTF count on HT20.
#define LLTF_SUB 64

static void csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) return;
    s_frames++;
    const int raw = info->len / 2;
    if (raw <= 0) return;

    // Always emit exactly LLTF_SUB pairs. HT frames carry more subcarriers than
    // LLTF; the first LLTF_SUB of them cover the same low-index subcarriers.
    const int nsub = LLTF_SUB;
    const int src = raw < LLTF_SUB ? raw : LLTF_SUB;

    char *p = s_line;
    p = put_int(p, (int)g_seq++);
    *p++ = ',';
    p = put_int(p, nsub);
    *p++ = ',';
    p = put_int(p, (int)info->rx_ctrl.rssi);
    for (int k = 0; k < nsub; k++) {
        *p++ = ',';
        if (k < src) {
            p = put_int(p, (int)info->buf[2 * k + 1]);   // real
            *p++ = ',';
            p = put_int(p, (int)info->buf[2 * k]);       // imag
        } else {
            // short frame: pad with zeros so the width stays constant
            *p++ = '0';
            *p++ = ',';
            *p++ = '0';
        }
    }
    *p++ = '\n';
    fwrite(s_line, 1, (size_t)(p - s_line), stdout);
}

// An idle AP produces almost no frames, and CSI only exists for frames that
// actually arrive. Fire a steady UDP stream at the subnet broadcast address so
// every board on the AP sees a dense, self-generated 802.11 stream.
//
// Why broadcast and not unicast: the router isolates clients from each other,
// so a board-to-board unicast datagram never arrives. Broadcast frames still
// traverse the air (which is all CSI needs) even when the AP drops them before
// delivery, so this keeps the channel busy regardless of isolation.
//
// The broadcast address is DERIVED AT RUNTIME from the address the DHCP server
// handed out (see resolve_broadcast()). The original code hard-coded
// 192.168.5.255 -- the author's dorm network -- which meant a wrong network
// silently starved the traffic below: the board still connected, still printed
// frames, but the CSI callback rate collapsed and the failure looks like
// "the hardware is broken". Deriving it at runtime means the same firmware
// works on whatever router the board is handed.
static struct sockaddr_in g_dst;
static bool g_dst_ready = false;

static void resolve_broadcast(void)
{
    esp_netif_ip_info_t info;
    memset(&info, 0, sizeof(info));

    esp_netif_t *netif = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
    if (netif && esp_netif_get_ip_info(netif, &info) == ESP_OK) {
        // esp_ip4_addr_t in ESP-IDF v5.x is `struct { uint32_t addr; }` -- a
        // single host-order-independent word, NOT a 4-byte array like in v4.x.
        // The old code did `info.ip.addr[0] .. addr[3]`, which does not even
        // compile against v5.5.6 ("subscripted value is neither array nor
        // pointer nor vector").
        //
        // Byte order: esp_netif stores the address as a plain uint32 in
        // network byte order (see esp_netif_lwip.c: `server_ip = htonl(info.ip.addr)`,
        // `range_start_ip = server_ip & htonl(info.netmask.addr)`). So to get
        // the address in the same "a.b.c.d" integer form the ESP-IDF code
        // uses, apply htonl() to it.
        uint32_t ip = htonl(info.ip.addr);
        uint32_t mask = htonl(info.netmask.addr);
        uint32_t bcast = (ip & mask) | ~mask;

        g_dst.sin_family = AF_INET;
        g_dst.sin_port = htons(5005);
        g_dst.sin_addr.s_addr = htonl(bcast);

        ESP_LOGI(TAG, "ip=" IPSTR " netmask=" IPSTR " gw=" IPSTR,
                 IP2STR(&info.ip), IP2STR(&info.netmask), IP2STR(&info.gw));
        ESP_LOGI(TAG, "traffic target: %u.%u.%u.%u",
                 (unsigned)((bcast >> 24) & 0xFF), (unsigned)((bcast >> 16) & 0xFF),
                 (unsigned)((bcast >> 8) & 0xFF), (unsigned)(bcast & 0xFF));
        g_dst_ready = true;
    } else {
        ESP_LOGW(TAG, "no IP yet, traffic task will not start");
    }
}

static void traffic_task(void *arg)
{
    // Wait for DHCP to hand out an address -- without it there is no subnet
    // to broadcast into.
    for (int i = 0; i < 100 && !g_dst_ready; i++) {
        resolve_broadcast();
        if (!g_dst_ready) vTaskDelay(pdMS_TO_TICKS(200));
    }
    if (!g_dst_ready) {
        ESP_LOGW(TAG, "could not resolve broadcast address, no self-generated traffic");
        vTaskDelete(NULL);
        return;
    }

    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGW(TAG, "socket() failed, no self-generated traffic");
        vTaskDelete(NULL);
        return;
    }
    int bcast = 1;
    setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &bcast, sizeof(bcast));

    char payload[64] = {0};
    uint32_t n = 0;
    while (1) {
        payload[0] = (char)(n++ & 0xFF);
        sendto(sock, payload, sizeof(payload), 0,
               (struct sockaddr *)&g_dst, sizeof(g_dst));
        vTaskDelay(pdMS_TO_TICKS(2));   // ~500 packets/s
    }
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }

    s_wifi_events = xEventGroupCreate();
    esp_netif_init();
    esp_event_loop_create_default();
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&init_cfg);

    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event, NULL);

    wifi_config_t wifi_cfg = {0};
    // Credentials come from the build, never from the source. Pass them at
    // compile time:
    //   idf.py -DWIFI_SSID=\"MyAP\" -DWIFI_PASS=\"secret\" build
    // The defaults below only exist so a fresh clone compiles.
#ifndef WIFI_SSID
#define WIFI_SSID "YOUR_SSID"
#endif
#ifndef WIFI_PASS
#define WIFI_PASS "YOUR_PASSWORD"
#endif
    strcpy((char *)wifi_cfg.sta.ssid, WIFI_SSID);
    strcpy((char *)wifi_cfg.sta.password, WIFI_PASS);
    wifi_cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;

    esp_wifi_set_mode(WIFI_MODE_STA);
    esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg);
    esp_wifi_start();

    EventBits_t bits = xEventGroupWaitBits(s_wifi_events, WIFI_CONNECTED_BIT,
                                           pdFALSE, pdTRUE, pdMS_TO_TICKS(20000));
    if (!(bits & WIFI_CONNECTED_BIT)) {
        ESP_LOGW(TAG, "no IP yet, continuing anyway");
    }

    // Force 20 MHz: the subcarrier count and layout we assume are HT20.
    //
    // NOTE: the enum member is WIFI_BW20, not WIFI_BW_HT20. The old
    // WIFI_BW_HT20 spelling only existed in older ESP-IDF (v4.x) and was
    // removed in v5.x. Compiling against v5.5.6 with the old name fails with
    // "'WIFI_BW_HT20' undeclared (first use in this function); did you mean
    // 'WIFI_BW20'?".
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20));

    uint8_t ch = 0; wifi_second_chan_t sec;
    esp_wifi_get_channel(&ch, &sec);
    ESP_LOGI(TAG, "channel=%u", (unsigned)ch);

    // Default power save wakes the radio only once per DTIM (~100 ms), which
    // is what pinned CSI callbacks near 1 fps no matter how fast we printed.
    esp_err_t e_ps = esp_wifi_set_ps(WIFI_PS_NONE);
    ESP_LOGI(TAG, "set_ps(NONE) -> %d (%s)", (int)e_ps, esp_err_to_name(e_ps));
    // Also raise the UART baud so the host is not the limiting factor.
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, 921600));

    wifi_csi_config_t csi_cfg;
    memset(&csi_cfg, 0, sizeof(csi_cfg));
    // Take every LTF the driver offers (more frames = higher rate), but always
    // emit exactly LLTF_SUB subcarriers so all boards line up. HT frames carry
    // more subcarriers than LLTF; we keep the lower half, which is the LLTF
    // subcarrier set, and discard the rest.
    csi_cfg.lltf_en           = true;
    csi_cfg.htltf_en          = true;
    csi_cfg.stbc_htltf2_en    = true;
    csi_cfg.ltf_merge_en      = true;
    csi_cfg.channel_filter_en = false;
    csi_cfg.manu_scale        = false;
    csi_cfg.shift             = 0;
    csi_cfg.dump_ack_en       = false;

    esp_err_t e1 = esp_wifi_set_csi_rx_cb(&csi_cb, NULL);
    ESP_LOGI(TAG, "set_csi_rx_cb -> %d (%s)", (int)e1, esp_err_to_name(e1));
    esp_err_t e2 = esp_wifi_set_csi_config(&csi_cfg);
    ESP_LOGI(TAG, "set_csi_config -> %d (%s)", (int)e2, esp_err_to_name(e2));
    esp_err_t e3 = esp_wifi_set_csi(true);
    ESP_LOGI(TAG, "set_csi(true) -> %d (%s)", (int)e3, esp_err_to_name(e3));
    ESP_LOGI(TAG, "CSI enabled -- waiting for frames");
    xTaskCreate(traffic_task, "traffic", 4096, NULL, 5, NULL);

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(3000));
        ESP_LOGI(TAG, "callbacks so far: %d", s_frames);
    }
}
