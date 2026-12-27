# 留一受试者划分 (跨人) 下的最终对照
#
# 背景: 本轮最重要的发现 —— 原来的 val 划分 (train=受试1+2, val=受试1每动作
# 1个文件) **不能用于选模型**: 实测 val 最优 E3 与 test E3 的相关性只有
# r=0.068 (n=15)。同一个 val 曲线选不同 epoch, test E3 能差 17%
# (0.2927 vs 0.3427)。根因: val 测"记住受试者1", test 测"泛化到受试者3"。
#
# 修法: --split cross
#   train = 受试者1 (全部 29 文件)
#   val   = 受试者2 (全部 32 文件)  <- 跨人, 与 test 同性质
#   test  = 受试者3 (全部 27 文件)
#
# 对照四个最有代表性的配置:
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "x_native_ampdiff"; a = @("--arch", "native", "--feat", "ampdiff") },
    @{ tag = "x_dual_ampdiff";   a = @("--arch", "native", "--dual", "--motion-weight", "0.3", "--feat", "ampdiff") },
    @{ tag = "x_amp";            a = @("--feat", "amp") },
    @{ tag = "x_ampdiff_adapter"; a = @("--feat", "ampdiff") }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) -> $out ==="
    & $py $script @($r.a) --split cross --norm perlink --select combo `
        --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
