# 姿态语义口径下的最终对照
#
# 背景: 之前用 --select combo (E3活跃关节PCK + E4动静AUROC) 选模型。
# 实测 E4 的参考点用错了 —— 用真值站立姿态当原点时, 模型输出的"人级常数
# 偏置"会让静止帧偏离更大, AUROC 掉到 0.137 (比随机还差)。
# 而且 E4 本质是动作识别的问法, 姿态估计该用逐关节几何口径。
#
# 现在改用 --select pose:
#   score = 0.5*(角误差基线比, 越小越好取倒数) + 0.5*(活跃关节PCK基线比)
#   两者都赢才算数 (gate=1.0)
#
# 对照四个最有代表性的架构/特征组合:
#   native_ampdiff  自建encoder + 官方decoder, 幅度+差分拼接
#   dual_motion      双分支(自建encoder) + 辅助头
#   diff             纯时间差分 (单分支adapter)
#   natdualm_diff    双分支(自建encoder) + 纯差分
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "pose_native_ampdiff"; a = @("--arch", "native", "--feat", "ampdiff") },
    @{ tag = "pose_dual_ampdiff";   a = @("--arch", "native", "--dual", "--motion-weight", "0.3", "--feat", "ampdiff") },
    @{ tag = "pose_diff";           a = @("--feat", "diff") },
    @{ tag = "pose_natdualm_diff";  a = @("--arch", "native", "--dual", "--motion-weight", "0.3", "--feat", "diff") }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) -> $out ==="
    & $py $script @($r.a) --norm perlink --select pose --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
