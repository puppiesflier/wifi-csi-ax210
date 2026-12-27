# 最终轮: 把两条路线最好的东西合起来
#
# 已确认的最优单点:
#   native_ampdiff   (自建encoder+官方decoder, ampdiff特征)
#                     E3 0.3427  E4 0.618  E2 0.876  PCK 0.6278
#   dual_motion_combo (双分支+辅助头)
#                     E3 0.3744  E4 0.137  E2 0.900  PCK 0.6831
#
# 两条路线各有所长:
#   native = 单分支但 encoder 匹配我们的物理结构, E4 稳
#   dual   = 双分支门控 + 辅助头, E3/E2 强
#
# 尝试: 双分支, 但每个分支用**自建 encoder** (而不是 192->540 适配器)
#       -> 预期能同时拿到 native 的 E4 和 dual 的 E3
#
# 对照:
#   native_dual_ampdiff  双分支(自建encoder) + ampdiff + 辅助头
#   native_dual_diff     双分支(自建encoder) + diff
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "natdualm_ampdiff"; feat = "ampdiff"; mw = "0.3" },
    @{ tag = "natdualm_diff";    feat = "diff";    mw = "0.3" }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) -> $out ==="
    & $py $script --arch native --dual --motion-weight $r.mw --feat $r.feat `
        --norm perlink --select combo --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
