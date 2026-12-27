"""检查固件用到的 ESP-IDF 符号在各版本源码里是否存在。

要点: 一个符号可能定义在多个头文件里 (esp_wifi.h 只是入口, 真正的
#define 常量在 esp_wifi_types_generic.h / esp_wifi_types.h)。
所以按"符号在全仓任意头文件里出现过"来判定, 而不是只看单个头文件。
"""
import os
import sys
import zipfile

# 固件 main.c 里用到的符号, 按类别列出 (不绑定到具体头文件)
GROUPS = {
    "WiFi 核心": [
        "esp_wifi_init", "esp_wifi_set_mode", "esp_wifi_set_config", "esp_wifi_start",
        "esp_wifi_connect", "esp_wifi_set_bandwidth", "esp_wifi_get_channel",
        "esp_wifi_set_ps", "esp_wifi_set_csi_rx_cb", "esp_wifi_set_csi_config",
        "esp_wifi_set_csi",
    ],
    "WiFi 类型与常量": [
        "wifi_csi_config_t", "wifi_csi_info_t", "wifi_init_config_t",
        "WIFI_INIT_CONFIG_DEFAULT", "WIFI_BW_HT20", "WIFI_AUTH_WPA2_PSK",
        "WIFI_PS_NONE", "WIFI_MODE_STA",
    ],
    "netif": [
        "esp_netif_init", "esp_netif_create_default_wifi_sta", "esp_netif_get_ip_info",
        "esp_netif_ip_info_t", "esp_netif_t",
        # 广播地址运行时推导所需
        "esp_netif_get_handle_from_ifkey", "ip4_addr_t", "IPSTR", "IP2STR",
    ],
    "事件": [
        "esp_event_loop_create_default", "esp_event_handler_register",
        "WIFI_EVENT", "IP_EVENT", "WIFI_EVENT_STA_START", "WIFI_EVENT_STA_DISCONNECTED",
        "IP_EVENT_STA_GOT_IP",
    ],
    "日志/错误": ["ESP_LOGI", "ESP_LOGW", "ESP_ERROR_CHECK", "esp_err_to_name", "ESP_LOGE"],
    "NVS": ["nvs_flash_init", "nvs_flash_erase"],
    "UART": ["uart_set_baudrate", "UART_NUM_0"],
    "lwip socket": ["setsockopt", "SO_BROADCAST", "inet_addr", "htons", "AF_INET", "SOCK_DGRAM"],
    "FreeRTOS": ["xEventGroupCreate", "xEventGroupSetBits", "xEventGroupWaitBits",
                 "vTaskDelay", "xTaskCreate", "pdMS_TO_TICKS", "BIT0"],
}


def check_zip(zip_path, label):
    z = zipfile.ZipFile(zip_path)
    # 把所有 .h 拼成一个大文本, 一次查找
    buf = []
    for n in z.namelist():
        if n.endswith(".h") and ("include" in n or "components" in n):
            try:
                buf.append(z.read(n).decode("utf-8", errors="ignore"))
            except Exception:
                pass
    blob = "\n".join(buf)
    nfiles = len(z.namelist())
    z.close()

    print(f"\n{'=' * 70}")
    print(f"{label}   ({nfiles} 个文件, {len(blob) / 1e6:.1f} MB 头文件)")
    print("=" * 70)

    missing_all = []
    for group, syms in GROUPS.items():
        missing = [s for s in syms if s not in blob]
        if missing:
            missing_all.extend(missing)
            print(f"  [MISSING] {group}")
            for m in missing:
                print(f"             缺失: {m}")
        else:
            print(f"  [OK      ] {group}  ({len(syms)} 个符号全部存在)")
    return missing_all


if __name__ == "__main__":
    tmp = os.path.join(os.environ.get("TEMP", "/tmp"), "espidf_probe")
    out = {}
    for ver, fn in [("v5.3.6", "esp-idf-v5.3.6.zip"), ("v5.5.6", "esp-idf-v5.5.6.zip")]:
        p = os.path.join(tmp, fn)
        if not os.path.exists(p):
            print(f"跳过 {ver}: {p} 不存在")
            continue
        out[ver] = check_zip(p, f"ESP-IDF {ver}")

    print(f"\n{'=' * 70}")
    print("结论")
    print("=" * 70)
    for ver, miss in out.items():
        if miss:
            print(f"  {ver}: 缺 {len(miss)} 个符号 -> {miss}")
        else:
            print(f"  {ver}: 固件用到的全部符号都存在 ✓")
