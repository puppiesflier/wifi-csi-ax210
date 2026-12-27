# ESP32 CSI + 姿态同步采集 一键启动 (Windows)
# ================================================
# 用法:
#   .\run_collect.ps1                        # 自动探测串口, 本机摄像头
#   .\run_collect.ps1 -Ports COM3 COM4 COM5   # 显式指定串口
#   .\run_collect.ps1 -Https                 # 跨设备 (手机当摄像头, 需 https)
#   .\run_collect.ps1 -TargetFps 30          # 固定重采样帧率 (官方 T=20 窗口跨 0.67s)
#
# 停止: Ctrl-C
param(
    [string[]]$Ports = @(),
    [switch]$Https,
    [double]$TargetFps = 0,
    [int]$ServePort = 8050
)

$ErrorActionPreference = "Stop"
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch { }

# ---- 依赖检查 ----
$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { Write-Host "找不到 python" -ForegroundColor Red; exit 1 }
try { python -c "import serial" 2>&1 | Out-Null; if ($LASTEXITCODE -ne 0) { throw "" } }
catch {
    Write-Host "缺少 pyserial, 正在安装..." -ForegroundColor Yellow
    python -m pip install pyserial --quiet
}
python -c "import numpy" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "缺少 numpy, 正在安装..." -ForegroundColor Yellow
    python -m pip install numpy --quiet
}

# ---- 端口占用检查 ----
$busy = Get-NetTCPConnection -LocalPort $ServePort -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host "端口 $ServePort 已被占用 (PID $($busy[0].OwningProcess))。" -ForegroundColor Yellow
    Write-Host "先关掉那个进程, 或换端口: .\run_collect.ps1 -ServePort 8060" -ForegroundColor Yellow
    exit 1
}

# ---- 组装参数 ----
$args = @("-u", "cv_collect.py", "--serve-port", $ServePort)
if ($Ports.Count -gt 0) { $args += @("--ports") + $Ports }
else { Write-Host "未指定 --ports, 将自动探测串口 (注意: 蓝牙串口会被自动排除)" -ForegroundColor DarkGray }
if (-not $Https) { $args += "--http" }
if ($TargetFps -gt 0) { $args += @("--target-fps", $TargetFps) }

Write-Host ""
Write-Host "  启动采集服务..." -ForegroundColor Cyan
Write-Host "  浏览器打开: http://127.0.0.1:$ServePort/" -ForegroundColor Green
if ($Https) {
    Write-Host "  跨设备: https://<本机IP>:$ServePort/  (手机首次要接受证书警告)" -ForegroundColor Green
}
Write-Host "  停止: Ctrl-C" -ForegroundColor DarkGray
Write-Host ""

Push-Location $Dir
try { & $py @args } finally { Pop-Location }
