# ESP32 固件编译烧录指南（Windows）

> 编写日期：2026-11-21
> 适用：ESP32-S3 × 3 块 + Windows 11
> 固件源码：`wiflow-esp32/firmware/idf-csi/`（交接包提供，ESP-IDF 版）

---

## 零、先看这张表

| 步骤 | 需要什么 | 状态 |
|---|---|---|
| 1. 装 ESP-IDF | 官方安装器（~2.5 GB） | ✅ **已装完**（见 §0.1） |
| 2. 改广播地址 | `main.c` | ✅ **已改成运行时自动推导，不用改** |
| 3. 修 IDF v5.x API 兼容 | `main.c` | ✅ **已修 2 处**（见 §0.2） |
| 4. 编译固件 | 编译时传入 WiFi 凭据 | ✅ **已编译通过**（见 §0.5） |
| 5. 烧录 3 块板 | 3 根数据线 | ⬜ 等硬件 |
| 6. 验证出真数据 | 采集界面 | ⬜ 等硬件 |
| 7. 正式采集 | 路由器 + 开阔场地 | ⬜ |

> **软件侧全部就绪。只差真实 WiFi 凭据 + 硬件。**

---

## 0.5 已验证的编译产物（2026-11-22）

用占位凭据（`TestAP` / `testpass123`）完整跑通了一遍，三个烧录产物都出来了：

```
build/csi_check.bin                      781.9 KB   → 烧到 0x10000
build/bootloader/bootloader.bin           20.2 KB   → 烧到 0x0
build/partition_table/partition-table.bin  3.0 KB   → 烧到 0x8000
```

**验证结果**：

| 检查项 | 结果 |
|---|---|
| 目标架构 | `Tensilica Xtensa Processor`（esp32s3）✓ |
| 凭据是否进了 bin | `strings csi_check.bin` 能读到 `TestAP` / `testpass123` ✓ |
| bootloader 大小 | 0x50c0 字节，37% 空闲 ✓ |
| `main.c` 单独编译 | PASS，凭据宏 `-DWIFI_SSID="TestAP"` 正确进入命令 ✓ |

> ⚠️ **现在这个 bin 里是占位凭据，不能直接烧** —— 烧上去板子连不上任何 WiFi。
> 拿到真实 SSID/密码后重编一次即可（增量编译只重编 `main.c` + 重新链接，很快）：
>
> ```powershell
> cd D:\WiFi-CSI\wiflow-esp32\firmware
> # 改 _build_test.ps1 里的 $idfArgs 两行
> powershell -ExecutionPolicy Bypass -File .\_build_test.ps1
> ```

---

## 0.1 本机 ESP-IDF 实际安装位置

| 内容 | 路径 |
|---|---|
| ESP-IDF 源码 | `D:\WiFi-CSI\application\v5.5.6\esp-idf`（v5.5.6，0.53 GB） |
| 工具链（14 个） | `C:\Users\25001\.espressif\tools\`（3.64 GB） |
| Python venv | `C:\Users\25001\.espressif\python_env\idf6.3_py3.13_env`（含 esptool 5.6.0） |
| 编译器 | `C:\Users\25001\.espressif\tools\xtensa-esp-elf\esp-16.1.0_20260609\xtensa-esp-elf\bin\xtensa-esp32s3-elf-gcc.exe` |

**激活环境（普通 PowerShell 里）**：

```powershell
$idf = "D:\WiFi-CSI\application\v5.5.6\esp-idf"
$envLines = & "C:\Users\25001\.espressif\python_env\idf6.3_py3.13_env\Scripts\python.exe" `
    "$idf\tools\idf_tools.py" export --format key-value 2>$null
foreach ($line in $envLines) {
    if ($line -match "^([^=]+)=(.*)$") {
        Set-Item -Path "env:$($Matches[1])" -Value $Matches[2]
    }
}
$env:IDF_PATH = $idf
```

> ⚠️ **必须用上面这个 venv 的 python**，不能用系统的 Python 3.13 ——
> 系统 Python 缺 `esp_pylib`，`idf.py` 会直接报 `No module named 'esp_pylib'`。

---

## 0.2 交接包固件的两处 IDF v5.x 不兼容（已修）

交接包作者写固件时用的是 IDF v4.x。两个符号在 v5.x 变了名字/结构，
**编译直接失败**。这属于交接包的隐藏缺口，他 README 里没提。

### 修复 1：`WIFI_BW_HT20` → `WIFI_BW20`

```c
// 交接包原文（v4.x）：
ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
// v5.5.6 里已经叫 WIFI_BW20：
ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20));
```

报错原文：

```
error: 'WIFI_BW_HT20' undeclared (first use in this function); did you mean 'WIFI_BW20'?
```

### 修复 2：`esp_ip4_addr_t` 不再是 4 字节数组

交接包（和我最初改的版本）按 v4.x 的结构写：

```c
uint32_t ip = ((uint32_t)info.ip.addr[0] << 24) | ... info.ip.addr[3];
```

但 v5.x 里 `esp_ip4_addr_t` 是**单个 uint32**：

```c
struct esp_ip4_addr {
    uint32_t addr;   /*!< IPv4 address */
};
```

报错原文：

```
error: subscripted value is neither array nor pointer nor vector
```

正确写法（对齐 ESP-IDF 自己的用法，见 `esp_netif_lwip.c`）：

```c
uint32_t ip   = htonl(info.ip.addr);
uint32_t mask = htonl(info.netmask.addr);
uint32_t bcast = (ip & mask) | ~mask;
```

> `htonl` 不是多余的：esp_netif 存的是**网络字节序**的 uint32，
> IDF 内部代码也是先 `htonl()` 再做位运算的。少了它算出的广播地址是错的，
> 现象是"板子连上了但 CSI 帧率极低"（见 §2）。

### 位置

| 文件 | 位置 |
|---|---|
| [main.c](file:///D:/WiFi-CSI/wiflow-esp32/firmware/idf-csi/main/main.c#L242-L249) | `WIFI_BW20` |
| [main.c](file:///D:/WiFi-CSI/wiflow-esp32/firmware/idf-csi/main/main.c#L126-L155) | 广播地址推导 |

---

## 0.3 三个"编译卡住"的坑（都会让人误判成环境坏了）

### 坑 1：目标芯片默认是 esp32，不是 esp32s3

ESP-IDF 在没明确指定 target 时**默认用 esp32**
（`tools/cmake/targets.cmake` 里 `set(env_idf_target esp32)` 那条分支）。

交接包的 `sdkconfig.defaults` 只写了 `CONFIG_ESP_WIFI_CSI_ENABLED=y`，**没锁 target**。
后果：编出来的 bin 刷到 S3 上**跑不起来**，表现为"烧录成功但板子毫无反应"。

**已修**：[sdkconfig.defaults](file:///D:/WiFi-CSI/wiflow-esp32/firmware/idf-csi/sdkconfig.defaults) 加了

```
CONFIG_IDF_TARGET="esp32s3"
```

> 注意格式必须是 `"esp32s3"`（带引号、单行），CMake 靠正则
> `^CONFIG_IDF_TARGET="[^"]+"$` 从 sdkconfig.defaults 里认它。

### 坑 2：ccache 会挂死，编译进程在跑但零产出

ESP-IDF 的 `tools/tools.json` 给 ccache 设了 `IDF_CCACHE_ENABLE=1`，
于是每条编译命令都被 `"esp-idf-configdep ccache gcc"` 包一层。

而 ccache 的默认缓存目录 `%LOCALAPPDATA%\ccache` 在本机**不可写**，
ccache 会**挂住不返回**。现象极具误导性：

```
编译进程在跑 ✓
.obj 产出 = 0 ✗
每个文件间隔 40 秒
CPU 占用 24%
```

**判断方法**：如果 `ninja` 在跑但 `build/**/*.obj` 一直是 0，就是这个问题。

**解法**：`$env:IDF_CCACHE_ENABLE = "0"`（**必须在 export 之后设**，
因为 `idf_tools.py export` 会把它设回 1）。

### 坑 3：`-D` 在 PowerShell 里不能写成续行多参数

```powershell
# ❌ 语法错误：Unexpected token
idf.py `
    -DWIFI_SSID=xxx `
    -DWIFI_PASS=yyy build

# ✅ 用数组传参
$idfArgs = @("-DWIFI_SSID=xxx", "-DWIFI_PASS=yyy", "build")
& python "$idf\tools\idf.py" @idfArgs
```

---

## 0.3之二、编译为什么这么慢（重要：本机必读）

**症状**：编译进程在跑、CPU 有占用，但每个文件要 40～700 秒。
全量 1143 个目标按这速度要十几个小时。

### 实测数据（同一台机器、同一批文件、**无其他负载**）

| 场景 | 1 并发 | 4 并发 | 8 并发 |
|---|---|---|---|
| 裸 gcc | 1.5 s | 3.5 s | 46 s |
| `esp-idf-configdep` gcc | 2.1 s | 5.0 s | 128 s |
| `esp-idf-configdep ccache` gcc（默认缓存目录） | **挂死不返回** | | |

**两个独立问题**：

1. **ccache 挂死** —— 见 §0.3 坑 2。解法：`IDF_CCACHE_ENABLE=0`。
2. **并发到 8 就雪崩** —— gcc driver 每次要 fork 出 `cc1` + `as` 两个子进程，
   8 个 gcc = 24 个进程同时抢资源，单文件从 1.5 秒涨到 46 秒。

> ⚠️ 但真正的大头是电脑管家，见下一节 —— 它才是把编译拖到 100～700 秒/文件的元凶。

### ⚠️ 但真正的元凶是微软电脑管家

关掉 ccache、关掉 configdep、降到 `-j 4` 之后，编译**仍然**是 100 秒/文件。
用「进程 CPU 增量」做严格归因（编译 86.3 秒，测所有进程的 CPU 增量）：

```
MSPCManagerService   252.8 s   ← 占满近 3 个核
Trae CN               55.8 s
promecefpluginhost    15.7 s
...
所有 xtensa-esp32s3-elf-gcc / cc1   连 TOP 10 都进不去（CPU ≈ 0）
```

**gcc 的 CPU 是 0，说明它不是在算，是在等** —— 等微软电脑管家放行。

#### 这个东西是哪来的

你可能没印象，因为它**不是你装的**，是系统预装的商店应用：

```
服务名 : "PCManager Service Store"（显示名 "Microsoft PC Manager Service"）
        StartMode = Auto（开机自启）
路径   : C:\Program Files\WindowsApps\Microsoft.MicrosoftPCManager_3.17.11.0_x64__8wekyb3d8bbwe\
核心   : BGADefMgr.exe（5.2 MB，BGA = Behavior Guard Analyzer，行为扫描引擎）
```

它是随 Windows/商店自动装上的，界面可能从没打开过。

#### 它对并发极其敏感（这是关键）

单独跑一批同样的文件，实测：

| 并发 | 总耗时 | 每文件 | 管家 CPU 增量 |
|---|---|---|---|
| **1** | **1.7 s** | **1.7 s** | **1.4 s** ← 管家几乎不干活 |
| 2 | 2.3 s | 1.1 s | 3.3 s |
| 3 | 3.0 s | 1.0 s | 5.5 s |
| 8 | 86.3 s | 10.8 s | 252.8 s ← 雪崩 |

**并发越低，管家越不干预，编译越快。**
`-j 1` 反而是最优解 —— 这跟"多核就多开"的直觉正好相反。

### 👉 想彻底解决（可选，需要你手动做）

**打开「微软电脑管家」→ 防护设置 → 排除项 → 添加文件夹**，加这两个目录：

```
D:\WiFi-CSI
C:\Users\25001\.espressif
```

加完后 575 个目标约 10 分钟跑完，不用等 2 小时。

> 火绒（`HipsDaemon`）实测 30 秒 CPU 增量 = 0，不是瓶颈，可以不管。
> Windows Defender 的实时保护实测本来就是关闭的。

**加排除项前后可以这样自测**：

```powershell
$gcc = "C:\Users\25001\.espressif\tools\xtensa-esp-elf\esp-16.1.0_20260609\xtensa-esp-elf\bin\xtensa-esp32s3-elf-gcc.exe"
$sw = [Diagnostics.Stopwatch]::StartNew()
& $gcc -c "D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi\main\main.c" -o "$env:TEMP\probe.obj"
$sw.Stop()
"编译耗时: $([math]::Round($sw.Elapsed.TotalSeconds,1)) 秒"   # 1~4 秒 = 正常
```

### 不改系统设置的替代方案（当前采用）

低并发 + 安静运行，**不要在编译期间跑任何别的命令**：

```powershell
cd D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi\build
ninja -j 2 all
```

实测速率约 **4 个目标/分钟**，剩余 575 个目标约 2 小时。
断点续编没问题（ninja 靠 `.ninja_log` 和 mtime 判断，已编过的不会重编）。

> ⚠️ 编译期间**不要**用 `Get-ChildItem -Recurse` 扫 build 目录、
> 不要跑 `Get-Counter`、不要开新的编译 —— 这些都会和编译抢资源，
> 实测能把单文件从 1.7 秒拖到 120 秒以上。

---

## 0.4 一键编译脚本（推荐用这个）

已写好 [firmware/_build_test.ps1](file:///D:/WiFi-CSI/wiflow-esp32/firmware/_build_test.ps1)，
它把上面几个坑全都处理好了：

```powershell
cd D:\WiFi-CSI\wiflow-esp32\firmware
powershell -ExecutionPolicy Bypass -File .\_build_test.ps1
```

脚本做的事：
- 用 ESP-IDF 自带的 venv python（不是系统 Python）
- `IDF_TARGET=esp32s3`
- 关掉 ccache 和 configdep 两个包装层
- 把 `CCACHE_DIR` 指到可写目录兜底
- `-j 4`（实测最优点）
- 输出产物列表 / 目标芯片核对 / 凭据是否进了编译的核对

拿到真凭据后改这两行：

```powershell
$idfArgs = @("-DWIFI_SSID=你的WiFi名", "-DWIFI_PASS=你的WiFi密码", "build")
```

> ⚠️ 脚本文件必须是 **UTF-8 with BOM**。PowerShell 5 读无 BOM 的 UTF-8 会把
> 中文注释按 ANSI 解码，可能把后面的代码行吞掉（表现为变量莫名其妙是 null）。
> 用记事本另存为时选「UTF-8」不会带 BOM，用 VS Code 右下角点「UTF-8」→「UTF-8 with BOM」。

### 只想快速验证 main.c 能不能编过（不用等全量）

全量有 1143 个编译目标。可以单独验 main.c：

```powershell
python D:\WiFi-CSI\wiflow-esp32\firmware\_compile_main.py
```

它从 `build/compile_commands.json` 里取出 main.c 的真实编译命令并执行，
同时打印凭据宏和目标芯片的核对结果。

> 这个脚本**已经跑通**，输出：
> ```
> 凭据宏检查:
>   WIFI_SSID 宏: 有  -DWIFI_SSID="TestAP"
>   WIFI_PASS 宏: 有  -DWIFI_PASS="testpass123"
>   编译器: ...xtensa-esp32s3-elf-gcc.exe
>   目标芯片: esp32s3  OK
> 退出码: 0   耗时: 20.4s
> 结果: PASS  main.c 编译通过
> ```

---

## 一、装 ESP-IDF（Windows）

### 1.1 ⚠️ 官方已换成新安装器，老链接全部 404

之前流传的 `esp-idf-windows-installer-2.3.4.exe` 之类的链接**已经全部失效（404）**，
因为官方改用了新的 **ESP-IDF Installation Manager**（代号 `eim`）。

**且本机网络访问 GitHub 不通**（实测 `github.com` → HTTP 000），
所以必须走 Espressif 官方镜像。

> ℹ️ 后续实测 GitHub 已恢复可达（`github.com` / `api.github.com` / release 下载均返回 200），
> 镜像不再是必须，但保留镜像参数也不影响。

### 1.2 下载（已实测可达，SHA256 已核对）

我已把安装器下到本机：

| 文件 | 大小 | 位置 |
|---|---|---|
| **GUI 安装器**（推荐） | 34.4 MB | `C:\Users\25001\Downloads\eim-gui-windows-x64.exe` |
| CLI 安装器（备用） | 22.2 MB | `C:\Users\25001\Downloads\eim-cli-windows-x64.exe` |

SHA256 与官方 `eim.json` 清单一致：
`24b33b44131a88064c680783cecf713766c7225274868245489220d24219234b`

**要重新下载，用这个镜像地址**（已实测 HTTP 200）：

```
https://dl.espressif.com/github_assets/espressif/idf-im-ui/releases/download/v0.22.0/eim-gui-windows-x64.exe
```

镜像规则（官方页面里的 `getDlEspressifUrl`）：
```
https://github.com/espressif/XXX/releases/download/VER/FILE
        ↓ 替换为
https://dl.espressif.com/github_assets/espressif/XXX/releases/download/VER/FILE
```

命令行下载（比浏览器稳）：

```powershell
curl.exe -L -o "$env:USERPROFILE\Downloads\eim-gui-windows-x64.exe" `
  "https://dl.espressif.com/github_assets/espressif/idf-im-ui/releases/download/v0.22.0/eim-gui-windows-x64.exe"
```

### 1.3 实际安装结果（本机已完成）

最终装在 **`D:\WiFi-CSI\application`**（用户指定），详细见 §0.1。

安装过程中踩的坑，留在下面备查：

| 坑 | 现象 | 处理 |
|---|---|---|
| `eim` 安装失败 | 只生成了 `.git/refs/tags`，`.git` 缺 `HEAD` 和 `config` | 手动补写这两个文件，git 即恢复识别（`ad20ded6` = v5.5.6） |
| 子模块卡住 | 卡在 `esp32c2-bt-lib`（蓝牙，用不到） | 只拉 13 个必需子模块（mbedtls / lwip / esp_wifi / esp_phy / esp_coex / tlsf / spiffs / micro-ecc / protobuf-c / unity / CMock / openthread ×2） |
| `idf_tools.py install` 卡在 riscv32-esp-elf | ESP32-S3 不用 RISC-V | 只装 esp32s3 需要的工具 |
| `export` 报 cmake/ninja/ccache 未装 | 缺三个构建工具 | 补装 |

### 1.4 CLI 版安装命令（可完全脚本化，可复现）

CLI 版支持 `--mirror` / `--idf-mirror` / `--pypi-mirror`：

```powershell
$cli = "C:\Users\25001\Downloads\eim-cli-windows-x64.exe"

& $cli install `
    --path "D:\WiFi-CSI\application" `
    --idf-versions "v5.5.6" `
    --target "esp32s3" `
    --mirror "https://dl.espressif.com/github_assets/espressif" `
    --idf-mirror "https://dl.espressif.com/github_assets/espressif" `
    --pypi-mirror "https://pypi.tuna.tsinghua.edu.cn/simple" `
    --install-all-prerequisites true `
    --non-interactive true `
    --locale cn
```

| 参数 | 作用 |
|---|---|
| `--path` | 安装根目录 |
| `--idf-versions` | ESP-IDF 版本（可逗号分隔多个） |
| `--target` | 目标芯片（`esp32s3`） |
| `--mirror` | 工具链下载镜像 ← **关键，绕过 GitHub** |
| `--idf-mirror` | ESP-IDF 源码下载镜像 |
| `--pypi-mirror` | Python 包镜像（清华源） |
| `--install-all-prerequisites` | 自动装 Windows 依赖（CMake/Ninja/MSI） |
| `--locale cn` | 中文界面 |

### 1.5 验证

```powershell
python "D:\WiFi-CSI\application\v5.5.6\esp-idf\tools\idf.py" --version
```

应输出 `ESP-IDF v5.5.x`。

### 1.6 备选：手动装（不走安装器）

如果安装器下载工具链时被网络卡住：

```powershell
# 1) 克隆 ESP-IDF
git clone -b v5.5.6 --recursive https://github.com/espressif/esp-idf.git D:\WiFi-CSI\application\v5.5.6\esp-idf

# 2) 用镜像装工具链
cd D:\WiFi-CSI\application\v5.5.6\esp-idf
install\windows\export.bat
```

---

## 二、广播地址（**已改成运行时自动推导，不用改**）

### 2.1 原本的问题

交接包的 `main.c` 第 113 行硬编码：

```c
dst.sin_addr.s_addr = inet_addr("192.168.5.255");   // 交接包作者宿舍的网段
```

**这是个隐蔽的坑**：地址写错时，固件**编译能过、板子能连上、能出帧**，
但自己发的 UDP 广播包发不出去 → CSI 回调帧率暴跌，
现象看起来像"硬件坏了"，排查方向完全被带偏。

而且交接包要交付的**路由器很可能是新的**，网段大概率不是 `192.168.5.x`，
所以硬编码的地址**必然是错的**。

### 2.2 现在的做法（我们已改）

改成**运行时从 DHCP 拿到的 IP 和子网掩码推导广播地址**：

```c
uint32_t ip    = htonl(info.ip.addr);
uint32_t mask  = htonl(info.netmask.addr);
uint32_t bcast = (ip & mask) | ~mask;    // 按子网掩码算广播地址
```

**好处**：同一个固件在任何路由器、任何网段、任何 DHCP 分配下都能用，
换网络**不用重编译**。

启动日志会打印实际值，可核对：

```
I (1234) csi: ip=192.168.10.219 netmask=255.255.255.0 gw=192.168.10.1
I (1240) csi: traffic target: 192.168.10.255
```

### 2.3 什么时候还需要手动确认

只有一种情况：**路由器用了非 /24 的掩码**（比如 /16 或 /20），
推导仍然正确，但你要确认日志里的 broadcast 与路由器一致。

核对方法：

```powershell
ipconfig
```

看 WLAN 的 IPv4 和子网掩码，`广播地址 = IP 段全置 1`（/24 时是 `192.168.x.255`）。

---

## 二之二、ESP-IDF 版本选哪个

**交接包没有写 ESP-IDF 版本**，这是个真实缺口（他的检查清单里只写了"装好 ESP-IDF"）。

### 我做的验证

我把两个候选版本的完整源码都下下来，逐个符号核对固件用到的 API：

| 检查项 | v5.3.6 | v5.5.6 |
|---|---|---|
| WiFi 核心 API（11 个） | ✅ | ✅ |
| WiFi 类型与常量（8 个） | ✅ | ✅ |
| netif API（9 个，含广播地址推导所需） | ✅ | ✅ |
| 事件 API（7 个） | ✅ | ✅ |
| 日志/错误（5 个） | ✅ | ✅ |
| NVS / UART / lwip / FreeRTOS（17 个） | ✅ | ✅ |
| **固件用到的全部符号** | **✅ 全部存在** | **✅ 全部存在** |

（脚本：`firmware/_api_check.py`，可复跑）

### 结论

**两个版本都能编译**，我建议用 **v5.5.6**：

- 它是官方版本清单里 `old: false` 的最新稳定版；
- 我们的固件只依赖上面这些**长期稳定的公共 API**，没有用任何内部/实验性接口；
- v5.5.6 的完整包（含子模块）是 2.1 GB，v5.3.6 的源码包只有 256 MB。

> 如果你更想跟同学的环境一致 —— **问他一句"你当时装的 ESP-IDF 是哪个版本"**。
> 固件本身不挑版本，但工具链版本会影响 `sdkconfig` 里的默认配置。
> 若他说的是 v5.x 的任意版本，直接用 v5.5.6 即可。

---

## 三、编译固件

### 3.1 准备 WiFi

路由器要求：
- **纯 WPA2-PSK**（WPA2/WPA3 混合模式 ESP32-S3 连不上，IP 会是 0.0.0.0）
- **信道 6**（交接包验证过的）
- 关闭 **AP 隔离**（否则板子之间互相看不见）

> ⚠️ 手机热点通常开 AP 隔离，**不要用**。必须用路由器。

### 3.2 编译（在 ESP-IDF 环境里）

```powershell
cd D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi

$idfArgs = @("-DWIFI_SSID=你的WiFi名", "-DWIFI_PASS=你的WiFi密码", "build")
& python "D:\WiFi-CSI\application\v5.5.6\esp-idf\tools\idf.py" @idfArgs
```

> ⚠️ 别用 `idf.py -Dxxx -Dyyy build` 的续行写法（PowerShell 语法错误），
> 用上面的数组形式。详见 §0.3 坑 3。

**凭据只在编译时传入，不写进源码** —— 这是交接包作者刻意的设计
（编译产物里会明文留下 SSID/密码，打包就会泄露）。

> ⚠️ 密码含特殊字符（`@` `#` `\`）时要转义，或用单引号：
> `-DWIFI_PASS='my#pass'`

> ℹ️ 交接包 `main/CMakeLists.txt` 有个 bug：`idf.py -DWIFI_SSID=xxx` 设的是
> **CMake 变量**，不会自动变成 C 宏，凭据根本进不了 `main.c`
> （现象：板子连不上 WiFi，IP 是 0.0.0.0）。
> **已修**——[main/CMakeLists.txt](file:///D:/WiFi-CSI/wiflow-esp32/firmware/idf-csi/main/CMakeLists.txt)
> 里有显式的 `target_compile_definitions` 转发。

### 3.3 编译产物

```
build/
├── bootloader/bootloader.bin      ← 0x0
├── partition_table/partition-table.bin  ← 0x8000
└── csi_check.bin                  ← 0x10000  ★app 在这里, 不是 0x0
```

---

## 四、烧录（3 块板都要烧）

### 4.1 接线

每块板：
- USB 数据线插电脑（**必须是数据线，不能是只供电的充电线**）
- 板子复位 → Windows 会识别为 "USB JTAG/serial debug unit"

### 4.2 看串口号

```powershell
python -m serial.tools.list_ports
```

输出形如：

```
COM7  USB JTAG/serial debug unit  [USB\VID_303A&PID_1001]
COM8  USB JTAG/serial debug unit  [USB\VID_303A&PID_1001]
COM9  USB JTAG/serial debug unit  [USB\VID_303A&PID_1001]
```

> **VID_303A** 是 Espressif 的厂商 ID。看到它才是 ESP32。
> 你机器上的 COM3–COM6 是蓝牙虚拟串口，不是板子。

### 4.3 烧录（推荐 idf.py）

一次烧一块（3 块板重复 3 次，换 `-p` 的端口）：

```powershell
idf.py -p COM7 flash
idf.py -p COM8 flash
idf.py -p COM9 flash
```

> `idf.py flash` 会**自动用对的地址**（0x0 / 0x8000 / 0x10000），
> 比手动 esptool 安全 —— 手动烧错地址会让板子卡在 `SHA-256 comparison failed` 重启循环。

### 4.4 手动 esptool（备用）

只有 `idf.py flash` 失败时才用：

```powershell
cd D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi\build

esptool --chip esp32s3 -p COM7 -b 460800 write-flash `
  --flash-mode dio --flash-freq 80m --flash-size 2MB `
  0x0     bootloader/bootloader.bin `
  0x8000  partition_table/partition-table.bin `
  0x10000 csi_check.bin
```

**三个文件都要烧，app 在 `0x10000` 不是 `0x0`。**
只烧 app 到 `0x0` 会覆盖 bootloader，板子陷入 SHA-256 失败重启循环。

---

## 五、验证出的是真数据（关键）

### 5.1 先关掉采集服务

**烧录前必须关掉 `cv_collect.py`** —— 它占着串口，esptool 会报：

```
device reports readiness to read but returned no data (multiple access on port?)
```

这个报错的意思是**端口被占用**，不是板子坏了。

### 5.2 用采集界面验证

```powershell
cd D:\WiFi-CSI\wiflow-esp32\host
powershell -ExecutionPolicy Bypass -File .\run_collect.ps1 -Ports COM7 COM8 COM9
```

浏览器打开 http://127.0.0.1:8050/，看「板子」表格：

| 现象 | 含义 |
|---|---|
| 状态 `ok`、帧率 20–30、累计帧在涨 | ✅ **成功**，固件出的是真数据 |
| 状态 `ok` 但帧率 **0**、累计帧不动 | ❌ 假数据（Arduino 版固件的已知问题）—— 检查是否烧成了 `legacy/csi_mesh` |
| 串口打不开 | ❌ 线是充电线 / 端口号错 / 驱动问题 |

### 5.3 捂天线测试

**手贴住板子天线 5 秒**，看「实时运动能量」曲线是否抬升。

- 抬升 → CSI 对物理接触有反应，硬件正常
- 不动 → 先查天线、查固件版本、查是否连上 WiFi（看串口日志 `channel=xx`）

---

## 六、常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `idf.py` 报 `No module named 'esp_pylib'` | 用了系统 Python 而不是 ESP-IDF 自带的 venv | 用 `C:\Users\25001\.espressif\python_env\idf6.3_py3.13_env\Scripts\python.exe`（见 §0.1） |
| 编译报 `unexpected token` | PowerShell 里把 `-D` 写成续行多参数 | 改用数组 `$idfArgs = @("-D...", "-D...", "build")`（§0.3 坑 3） |
| 编译进程在跑但 `.obj` 一直是 0 | ccache 挂死（缓存目录不可写） | `$env:IDF_CCACHE_ENABLE="0"`，**且必须在 export 之后**（§0.3 坑 2） |
| 编译出的 bin 刷到 S3 上毫无反应 | 目标芯片默认成了 esp32 | `sdkconfig.defaults` 加 `CONFIG_IDF_TARGET="esp32s3"`，删掉 `sdkconfig` 和 `build/` 重编（§0.3 坑 1） |
| 编译报 `WIFI_BW_HT20 undeclared` | 交接包固件用的是 IDF v4.x 写法 | 改成 `WIFI_BW20`（§0.2） |
| 编译报 `subscripted value is neither array nor pointer` | 交接包按 v4.x 当 `esp_ip4_addr_t` 是数组用 | 改成 `htonl(info.ip.addr)`（§0.2） |
| 编译报 `CMake Warning: Manually-specified variables were not used` | `main/CMakeLists.txt` 没转发 `-D`（交接包 bug） | 已修（§3.2） |
| 板子连不上 WiFi，IP 0.0.0.0 | 路由器 WPA2/WPA3 混合 | 改纯 WPA2-PSK |
| 板子连上但 peers=0 | 手机热点 AP 隔离 | 改用路由器 |
| CSI 帧率只有 ~1 fps | 电源保存导致 | 固件已调 `esp_wifi_set_ps(WIFI_PS_NONE)`，确认是新版 |
| 板子连上了但 CSI 帧率极低 | 广播地址算错（网络不匹配） | 看串口日志的 `traffic target:` 是否是本网段广播地址（§2） |
| 跑一段时间帧率崩掉、数据全丢 | 旧固件的 `put_int()` 溢出 bug（序号 >999 后错位） | 必须用交接包这版源码重编译 |
| `SHA-256 comparison failed` 重启循环 | app 烧到了 `0x0` | 用 `idf.py flash` 重烧，别手动指定地址 |
| esptool 报 `multiple access on port` | 采集服务占着串口 | 先关掉 `cv_collect.py` |

---

## 七、固件源码要点（读代码时用）

| 位置 | 内容 |
|---|---|
| `main.c:47` | `put_int()` —— 手写整数格式化，修复了 0–999 溢出 bug |
| `main.c:63` | `LLTF_SUB 64` —— HT20 的子载波数，与宿主端 `BOARD_WIDTH` 对应 |
| `main.c:65` | `csi_cb()` —— 输出 `seq,nsub,rssi,real0,imag0,...`（131 字段） |
| `main.c:121` | `resolve_broadcast()` —— **运行时推导广播地址**（不用改） |
| `main.c:158` | `traffic_task()` —— 每 2ms 发一个 UDP 广播包，保证信道忙（否则 CSI 帧率极低） |
| `main.c:242` | 强制 HT20（`WIFI_BW20`，v5.x 名字） |
| `main.c:253` | 关电源保存（否则帧率 ~1fps） |
| `main.c:259` | UART 波特率 921600（**必须**，否则宿主端解析跟不上） |
| `main/CMakeLists.txt` | **`-D` 凭据转发**（交接包 bug，已修） |
| `sdkconfig.defaults` | `CONFIG_IDF_TARGET="esp32s3"` + `CONFIG_ESP_WIFI_CSI_ENABLED=y`（Arduino core 默认关，是假数据的根因） |

---

## 八、烧录完之后

1. 验证 3 块板都出真数据（§5.2）
2. 确认路由器关掉 AP 隔离
3. **换到开阔场地**（现有数据全在宿舍采的，路由器与板子之间隔着柜子）
4. 按《采集协议》正式采集
5. 采完用 `esp32_npz_adapter.py` 转成官方同构格式

---

## 附：相关文件

| 内容 | 路径 |
|---|---|
| 固件源码 | `wiflow-esp32/firmware/idf-csi/` |
| Arduino 版固件（**禁止使用**） | `wiflow-esp32/firmware/legacy/csi_mesh/` |
| 一键编译脚本 | `wiflow-esp32/firmware/_build_test.ps1` |
| 单文件编译验证 | `wiflow-esp32/firmware/_compile_main.py` |
| API 兼容性核对 | `wiflow-esp32/firmware/_api_check.py` |
| 烧录前自检 | `wiflow-esp32/firmware/preflight_check.ps1` |
| 采集服务 | `wiflow-esp32/host/cv_collect.py` |
| 一键启动 | `wiflow-esp32/host/run_collect.ps1` |
| 交接包原文档 | `D:\WiFi-CSI\wiflow交接包\wiflow\README.md` §二 |
| 采集规范 | `D:\WiFi-CSI\doc\采集协议_发给同学.md` |
