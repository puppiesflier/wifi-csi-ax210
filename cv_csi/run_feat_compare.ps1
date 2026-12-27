# AX210 对照实验 v3: 双分支 + 多任务辅助头
#
# 目的:
#   1) 验证双分支 (amp/diff 门控融合) 是否比单分支强
#      —— 实测硬拼 384 维会让 diff 的动态信息被 amp 淹没
#   2) 验证辅助头 (窗口运动量回归) 能否把 E4 AUROC 拉起来
#   3) 验证 select=combo (E3/E4 加权) 是否比 select=exc 好
#      —— 实测 E3 和 E4 在优化上冲突
#
# 判据: E3 活跃关节 PCK + E4 动静 AUROC (用户已确认)
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    # 双分支 + 辅助头 + combo 选模型 (主实验)
    @{ tag = "dual_motion_combo"; a = @("--dual", "--motion-weight", "0.3", "--select", "combo") },
    # 双分支, 无辅助头 (隔离辅助头的贡献)
    @{ tag = "dual_plain_combo";  a = @("--dual", "--select", "combo") },
    # 单分支 amp + 辅助头 + combo (隔离双分支的贡献)
    @{ tag = "amp_motion_combo"; a = @("--motion-weight", "0.3", "--select", "combo") },
    # 双分支 + 辅助头 + 用 exc 选 (对照选模型标准)
    @{ tag = "dual_motion_exc";  a = @("--dual", "--motion-weight", "0.3", "--select", "exc") }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) -> $out ==="
    & $py $script @($r.a) --feat amp --norm perlink --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
