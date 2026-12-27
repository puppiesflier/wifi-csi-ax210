# 第四轮: 剔除静止帧训练 (针对诊断出的根因)
#
# 根因 (来自 diag_ax210_e2_e4_conflict.py):
#   动作文件里 70~85% 的帧是站立。站立帧上"关节往哪动"的方向是纯噪声,
#   但模型要花大量容量去拟合它们。证据:
#     amp_perlink 的 E2(全部) = -0.173, 但 E2(活跃) = 0.903
#     差值全部由静止帧贡献
#   而 oracle 检验证明 E2 与 E4 **不冲突** (oracle 两者都是 1.000),
#   所以这是模型容量分配问题, 不是指标问题。
#
# 做法: --min-excursion 过滤掉相对站立参考偏离过小的训练窗口
#
# 对照:
#   exc01_ampdiff   剔除静止帧 + ampdiff + 双分支 + 辅助头
#   exc02_ampdiff   更严格 (保留 38%)
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "exc01_dual_ampdiff"; thr = "0.01"; feat = "ampdiff"; extra = @("--dual", "--motion-weight", "0.3") },
    @{ tag = "exc02_dual_ampdiff"; thr = "0.02"; feat = "ampdiff"; extra = @("--dual", "--motion-weight", "0.3") },
    @{ tag = "exc01_dual_diff";    thr = "0.01"; feat = "diff";    extra = @("--dual", "--motion-weight", "0.3") }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) (min-excursion=$($r.thr)) -> $out ==="
    & $py $script @($r.extra) --feat $r.feat --norm perlink --select combo `
        --min-excursion $r.thr --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
