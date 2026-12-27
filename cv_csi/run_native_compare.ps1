# 第二轮: 自建 encoder (native) + 官方 decoder
#
# 动机: 探针实验证明官方 backbone 对 AX210 的逐关节方向一致率是随机线
# (0.41~0.505), 它学到的是 Intel 5300 的 18链路x30子载波 的映射。
# 但官方 **decoder** (DualAxialAttention + 热力图解码) 负责的是
# "空间特征 -> 关节坐标", 与物理链路无关, 值得迁移。
#
# 对照:
#   native          自建 encoder + 官方 decoder
#   native_diff     自建 encoder + 官方 decoder, 特征用 diff
#   native_ampdiff 自建 encoder + 官方 decoder, 特征用 ampdiff
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

$runs = @(
    @{ tag = "native_amp";      feat = "amp" },
    @{ tag = "native_diff";     feat = "diff" },
    @{ tag = "native_ampdiff";  feat = "ampdiff" }
)

foreach ($r in $runs) {
    $out = "D:\WiFi-CSI\results\wiflow_ax210_$($r.tag)"
    Write-Output "=== $($r.tag) -> $out ==="
    & $py $script --arch native --feat $r.feat --norm perlink --select combo `
        --out $out --epochs 60 2>&1 |
        Tee-Object -FilePath "$logdir\ax210_$($r.tag).log"
}
Write-Output "=== DONE ==="
