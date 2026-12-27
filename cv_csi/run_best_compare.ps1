# 第五轮: 在当前最优方案 (native + ampdiff) 上做改进
#
# 当前最优: native_ampdiff
#   test E3 0.3427 (基线 0.122 的 2.8倍)  E4 0.618  E2 0.876  PCK 0.6278
#
# 改进点 (来自 diag_ax210_e2_e4_conflict.py 的诊断):
#   静止帧上"关节往哪动"的方向是纯噪声 (E2(全部)=-0.173 vs E2(活跃)=0.903),
#   但模型要花容量拟合它们。-> 剔除静止帧训练
#
# 对照:
#   exc01  native + ampdiff + 剔除偏离<0.01 的窗口 (保留 61%)
#   exc02  native + ampdiff + 剔除偏离<0.02 的窗口 (保留 38%)
#   base   native + ampdiff (对照, 已在 native_ampdiff 里有)
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "native_exc01"; thr = "0.01" },
    @{ tag = "native_exc02"; thr = "0.02" }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) (native+ampdiff, min-excursion=$($r.thr)) -> $out ==="
    & $py $script --arch native --feat ampdiff --norm perlink --select combo `
        --min-excursion $r.thr --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
