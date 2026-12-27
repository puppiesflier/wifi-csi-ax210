# 烧录前环境自检
# ================
# 在**普通 PowerShell** 里跑, 逐项检查烧录所需的环境。
# ESP-IDF 相关的检查需要先在 ESP-IDF PowerShell 里跑, 或先执行 export.ps1。
#
#   powershell -ExecutionPolicy Bypass -File .\preflight_check.ps1

$ErrorActionPreference = "Continue"
$ok = 0; $warn = 0; $fail = 0

function Item($state, $name, $detail) {
    switch ($state) {
        "OK"   { $script:ok++;   Write-Host "  [OK]   $name" -ForegroundColor Green;  if ($detail) { Write-Host "         $detail" -ForegroundColor DarkGray } }
        "WARN" { $script:warn++; Write-Host "  [WARN] $name" -ForegroundColor Yellow; if ($detail) { Write-Host "         $detail" -ForegroundColor DarkGray } }
        "FAIL" { $script:fail++; Write-Host "  [FAIL] $name" -ForegroundColor Red;    if ($detail) { Write-Host "         $detail" -ForegroundColor DarkGray } }
    }
}

Write-Host ""
Write-Host "=== ESP32 固件烧录环境自检 ===" -ForegroundColor Cyan
Write-Host ""

# ---------- 1. ESP-IDF ----------
Write-Host "1) ESP-IDF 工具链" -ForegroundColor Cyan
if ($env:IDF_PATH) {
    Item "OK" "IDF_PATH 已设置" $env:IDF_PATH
    if (Test-Path (Join-Path $env:IDF_PATH "export.ps1")) {
        Item "OK" "export.ps1 存在"
    } else {
        Item "WARN" "export.ps1 不存在" (Join-Path $env:IDF_PATH "export.ps1")
    }
} else {
    Item "FAIL" "IDF_PATH 未设置" "装 ESP-IDF v5.5.6 (eim 安装器), 或在 ESP-IDF PowerShell 里运行本脚本"
}

$idfpy = Get-Command idf.py -ErrorAction SilentlyContinue
if ($idfpy) { Item "OK" "idf.py 可用" $idfpy.Source }
else { Item "FAIL" "idf.py 不在 PATH" "需要 ESP-IDF PowerShell, 或先执行 export.ps1" }

# eim 安装器是否已下载
$eim = "$env:USERPROFILE\Downloads\eim-gui-windows-x64.exe"
if (Test-Path $eim) {
    $sz = [math]::Round((Get-Item $eim).Length / 1MB, 1)
    Item "OK" "eim 安装器已下载" "$eim  ($sz MB)"
} else {
    Item "WARN" "eim 安装器未下载" "镜像地址: https://dl.espressif.com/github_assets/espressif/idf-im-ui/releases/download/v0.22.0/eim-gui-windows-x64.exe"
}

# ---------- 2. 烧录工具 ----------
Write-Host ""
Write-Host "2) 烧录工具" -ForegroundColor Cyan
$esptool = Get-Command esptool -ErrorAction SilentlyContinue
if (-not $esptool) { $esptool = Get-Command esptool.py -ErrorAction SilentlyContinue }
if ($esptool) {
    Item "OK" "esptool 可用" $esptool.Source
} else {
    Item "WARN" "esptool 不在 PATH" "idf.py flash 通常自带 esptool, 一般不影响"
}

# ---------- 3. Python 依赖 ----------
Write-Host ""
Write-Host "3) Python 依赖" -ForegroundColor Cyan
$pyOk = $true
try { python --version 2>&1 | Out-Null } catch { $pyOk = $false }
if ($pyOk) {
    $ver = python --version 2>&1
    Item "OK" "python 可用" $ver
    # ESP-IDF v5.x 需要 3.9-3.12
    if ($ver -match "3\.(\d+)") {
        $minor = [int]$Matches[1]
        if ($minor -ge 9 -and $minor -le 12) {
            Item "OK" "Python 版本兼容 ESP-IDF v5.x"
        } elseif ($minor -ge 13) {
            Item "WARN" "系统 Python 3.13 与 ESP-IDF v5.x 不兼容" "官方安装器自带 Python 3.11, 用那个"
        }
    }
} else {
    Item "FAIL" "python 不在 PATH"
}

foreach ($mod in @("serial", "numpy")) {
    $found = $false
    try { python -c "import $mod" 2>&1 | Out-Null; if ($LASTEXITCODE -eq 0) { $found = $true } } catch { }
    if ($found) { Item "OK" "$mod 已安装" }
    else { Item "WARN" "$mod 未安装" "pip install $mod" }
}

# ---------- 4. 固件源码 ----------
Write-Host ""
Write-Host "4) 固件源码" -ForegroundColor Cyan
$fw = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "idf-csi"
$main = Join-Path $fw "main\main.c"
if (Test-Path $main) {
    Item "OK" "main.c 存在"
    $src = Get-Content $main -Raw
    # 广播地址: 已改成运行时从 DHCP 推导, 不再硬编码
    if ($src -match 'esp_netif_get_ip_info' -and $src -match 'resolve_broadcast') {
        Item "OK" "广播地址改为运行时推导 (换路由器无需重编译)"
    } elseif ($src -match 'inet_addr\("([\d.]+)"\)') {
        $bcast = $Matches[1]
        Item "WARN" "广播地址仍是硬编码" "固件里是 $bcast — 换路由器后 CSI 帧率会暴跌"
    }
    # 凭据占位检查
    if ($src -match '#define WIFI_SSID "YOUR_SSID"') {
        Item "OK" "SSID/密码用编译参数传入 (源码里是占位符, 这是正确的)"
    }
} else {
    Item "FAIL" "找不到 main.c" $main
}

# ---------- 5. 串口 ----------
Write-Host ""
Write-Host "5) 串口 (ESP32-S3 应显示 VID_303A)" -ForegroundColor Cyan
$ports = @()
try { $ports = python -c "from serial.tools import list_ports; [print(f'{p.device}|{p.description}|{p.hwid}') for p in list_ports.comports()]" 2>&1 } catch { }
$espPorts = @()
foreach ($line in $ports) {
    $l = "$line".Trim()
    if (-not $l -or -not $l.Contains("|")) { continue }
    $parts = $l -split "\|"
    if ($parts[2] -match "VID_303A") { $espPorts += $parts[0] }
}
if ($espPorts.Count -gt 0) {
    Item "OK" "检测到 $($espPorts.Count) 个 ESP32 串口" ($espPorts -join ", ")
} else {
    Item "WARN" "未检测到 ESP32 (VID_303A)" "插上板子再跑一次本脚本"
    $bt = @()
    foreach ($line in $ports) {
        $l = "$line".Trim()
        if ($l -and $l.Contains("|")) {
            $parts = $l -split "\|"
            if ($parts[2] -match "BTHENUM") { $bt += $parts[0] }
        }
    }
    if ($bt.Count -gt 0) {
        Item "OK" "已识别并排除蓝牙虚拟串口" ("$($bt -join ', ') — 这些不是板子, 采集脚本会自动跳过")
    }
}

# ---------- 6. 采集服务端口 ----------
Write-Host ""
Write-Host "6) 采集服务" -ForegroundColor Cyan
$busy = Get-NetTCPConnection -LocalPort 8050 -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Item "WARN" "端口 8050 已被占用 (PID $($busy[0].OwningProcess))" "烧录前要关掉它: 采集服务占着串口会让 esptool 报错"
} else {
    Item "OK" "端口 8050 空闲"
}

# ---------- 汇总 ----------
Write-Host ""
Write-Host "=== 汇总 ===" -ForegroundColor Cyan
Write-Host "  OK=$ok  WARN=$warn  FAIL=$fail"
if ($fail -eq 0) {
    Write-Host ""
    Write-Host "  环境就绪。下一步:" -ForegroundColor Green
    Write-Host "    1. 编译:  idf.py -DWIFI_SSID=`"xxx`" -DWIFI_PASS=`"yyy`" build"
    Write-Host "    2. 烧录:  idf.py -p COM7 flash   (3 块板各一次)"
    Write-Host "    3. 验证:  .\run_collect.ps1 -Ports COM7 COM8 COM9"
} else {
    Write-Host ""
    Write-Host "  有 FAIL 项, 先解决上面标红的部分。" -ForegroundColor Red
}
Write-Host ""
