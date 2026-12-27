# 用 ESP-IDF 编译固件 (验证环境 + 凭据转发)
#
# 四个必须显式设置的项, 每一个都对应一个真实踩过的坑:
#
#  1) IDF_TARGET=esp32s3  -- 不设的话 IDF 默认 esp32, 编出来的 bin 刷到 S3 上
#     跑不起来(sdkconfig.defaults 里也锁了一份, 这里是双保险)
#  2) CCACHE_DIR 指向可写目录 -- ESP-IDF 的 tools.json 给 ccache 设了
#     IDF_CCACHE_ENABLE=1, 于是每条编译命令都被 "esp-idf-configdep ccache gcc"
#     包一层。ccache 的默认缓存目录 (%LOCALAPPDATA%\ccache) 在本机不可写,
#     ccache 会**一直挂住不返回**: 表现是"编译进程在跑但一个 .obj 都不产出",
#     每个文件间隔 40 秒, 全量 1145 个目标要 12 小时。
#     实测: 裸 gcc 1.7 秒 / configdep 2.8 秒 / configdep+ccache(可写目录)
#     3.8 秒 / configdep+ccache(默认目录) 挂死。
#     所以**必须**把 CCACHE_DIR 指到可写的地方, 不能只是关掉 ccache。
#  3) IDF_TARGET / CCACHE_DIR 要在 export 之后重设 -- idf_tools.py export
#     会覆盖一部分环境变量(IDF_CCACHE_ENABLE 就是被它设回 1 的)。
#  4) -D 参数用数组传 -- PowerShell 里写成续行多参数是语法错误。
$ErrorActionPreference = "Continue"
$idf = "D:\WiFi-CSI\application\v5.5.6\esp-idf"
$fw  = "D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi"

# --- 环境准备 ---------------------------------------------------------------
$envLines = & "C:\Users\25001\.espressif\python_env\idf6.3_py3.13_env\Scripts\python.exe" `
    "$idf\tools\idf_tools.py" export --format key-value 2>$null
foreach ($line in $envLines) {
    if ($line -match "^([^=]+)=(.*)$") {
        Set-Item -Path "env:$($Matches[1])" -Value $Matches[2]
    }
}
$env:IDF_PATH = $idf
$env:IDF_TARGET = "esp32s3"

# 关掉 ccache 和 configdep 包装层。
#
# Why: 实测这两个包装层在本机都是**净负担**, 而且是并发时的真正瓶颈。
#   裸 gcc                        1 并发 1.5s / 4 并发 3.5s / 8 并发 46s
#   esp-idf-configdep gcc         1 并发 2.1s / 4 并发 5.0s / 8 并发 128s
#   esp-idf-configdep ccache gcc  默认缓存目录不可写 -> **挂死不返回**
#
# esp-idf-configdep 是 ESP-IDF 为"增量编译优化"加的包装, 它每次都要读写
# ninja 的 .ninja_deps 数据库; 多个实例并发写同一个文件就退化成长时间等待。
# 关掉它只是让全量编译慢一点点(重编所有文件), 但增量编译依然正常工作
# (ninja 靠 .ninja_log 和 mtime 判断, 不依赖 configdep)。
#
# 注意: 必须在 export 之后设, 因为 idf_tools.py export 会把
# IDF_CCACHE_ENABLE / IDF_CONFIGDEP_ENABLE 设回 1
# (tools/tools.json 里这些工具的 export_vars)。
$env:IDF_CCACHE_ENABLE = "0"
$env:IDF_CONFIGDEP_ENABLE = "0"

# ccache 目录也指到可写的地方兜底(万一某处又把它打开了)
$CacheDirPath = "C:\Users\25001\AppData\Local\Temp\ccache"
if (-not (Test-Path $CacheDirPath)) {
    New-Item -ItemType Directory -Force -Path $CacheDirPath | Out-Null
}
$env:CCACHE_DIR = $CacheDirPath

Write-Host "IDF_PATH   = $env:IDF_PATH"
Write-Host "IDF_TARGET = $env:IDF_TARGET"
Write-Host "CCACHE     = $env:IDF_CCACHE_ENABLE  (0 = 关掉)"
Write-Host "CONFIGDEP  = $env:IDF_CONFIGDEP_ENABLE  (0 = 关掉)"
Write-Host "CCACHE_DIR = $env:CCACHE_DIR  (writable: $(Test-Path $env:CCACHE_DIR))"
Write-Host "python     = $((Get-Command python -ErrorAction SilentlyContinue).Source)"
Write-Host "gcc        = $((Get-Command xtensa-esp32s3-elf-gcc -ErrorAction SilentlyContinue).Source)"
Write-Host ""

Push-Location $fw
try {
    Write-Host "=== 编译 (凭据走 -D) ===" -ForegroundColor Cyan
    # 用占位凭据先验证工具链通不通。真 SSID/密码拿到后重跑同一条命令即可,
    # 增量编译只重编 main.c, 很快。
    # 注意: -D 传的是 CMake 变量, main/CMakeLists.txt 里有显式转发到
    # target_compile_definitions 的逻辑, 凭据才会变成 C 宏进到 main.c。
    $idfArgs = @("-DWIFI_SSID=TestAP", "-DWIFI_PASS=testpass123", "build")
    # -j 2: 不是"越多核越快", 而是**越低越快**。
    # 微软电脑管家(系统预装的 Microsoft PC Manager)会对 gcc 生成的中间文件
    # 做实时扫描, 并发越高它越激进:
    #   -j1  1.7s/文件   管家 CPU 增量  1.4s   <- 管家几乎不干预
    #   -j2  1.1s/文件   管家 CPU 增量  3.3s
    #   -j8 10.8s/文件   管家 CPU 增量 252.8s  <- 雪崩
    # 详见 WINDOWS_烧录指南.md 的 "0.3之二、编译为什么这么慢"。
    #
    # 另外: 编译期间不要跑别的命令(Get-ChildItem -Recurse 扫 build 目录、
    # Get-Counter、开第二个编译), 实测能把单文件从 1.7s 拖到 120s+。
    & python "$idf\tools\idf.py" @idfArgs -- -j 2 2>&1 |
        Tee-Object -FilePath "$env:TEMP\build_live.txt" | Select-Object -Last 40
    Write-Host ""
    Write-Host "=== 产物 ===" -ForegroundColor Cyan
    Get-ChildItem "$fw\build" -Filter "*.bin" -ErrorAction SilentlyContinue |
        Select-Object Name, @{n="KB";e={[math]::Round($_.Length/1KB)}} | Format-Table -AutoSize
    Get-ChildItem "$fw\build" -Filter "*.elf" -ErrorAction SilentlyContinue |
        Select-Object Name, @{n="KB";e={[math]::Round($_.Length/1KB)}} | Format-Table -AutoSize
    Write-Host ""
    Write-Host "=== 目标芯片核对 ===" -ForegroundColor Cyan
    Select-String -Path "$fw\build\config\sdkconfig.h" -Pattern 'CONFIG_IDF_TARGET "' -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Line }
    Write-Host ""
    Write-Host "=== 凭据是否进了编译 ===" -ForegroundColor Cyan
    # CMake 缓存里能直接看到 -D 的值
    Select-String -Path "$fw\build\CMakeCache.txt" -Pattern "^WIFI_(SSID|PASS)" -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Line }
} finally {
    Pop-Location
}
