# LOSO 三折交叉验证 (跨人, 每个受试者都当过 test)
#
# 本轮的关键问题: legacy 与 cross 两个划分给出的架构排序**相反**:
#   legacy: 双分支最好 (0.3744 > 0.3427 > 0.3296)
#   cross : 纯 amp 单分支最好 (0.3866 > 0.2824 > 0.2096)
# 诊断结论 (diag_ax210_split_conclusion.py):
#   cross 划分下 val(unseen) 与 test 的排序 r = 0.943, 而 legacy 只有 0.068
#   => legacy 的排序是**选择效应**造成的假象 (它的 val 是 seen 受试者1,
#      按它选 epoch 等于选"拟合受试者1 最好"的 epoch)
#   => 结论以 cross/LOSO 为准
#
# 要用 LOSO 三折最终确认: amp 系 vs ampdiff 系 vs 双分支, 谁最泛化。
#
# 每折:
#   fold=0  train=受试者3  val=受试者2  test=受试者1
#   fold=1  train=受试者1  val=受试者3  test=受试者2
#   fold=2  train=受试者2  val=受试者1  test=受试者3
$ErrorActionPreference = "Continue"
$py = "D:\WiFi-CSI\wiflow-repro\.venv\Scripts\python.exe"
$script = "D:\WiFi-CSI\cv_csi\train_wiflow_pose_ax210.py"
$logdir = "D:\WiFi-CSI\wiflow-repro\repo\logs"

# 配置: 三个最有代表性的
$cfgs = @(
    @{ tag = "amp";       a = @("--feat", "amp") },
    @{ tag = "ampdiff";   a = @("--feat", "ampdiff") },
    @{ tag = "dual";      a = @("--dual", "--motion-weight", "0.3", "--feat", "amp") }
)

for ($f = 0; $f -lt 3; $f++) {
    foreach ($c in $cfgs) {
        $out = "D:\WiFi-CSI\results\wiflow_ax210_loso_$($c.tag)_f$f"
        Write-Output "=== loso $($c.tag) fold $f -> $out ==="
        & $py $script --split loso --fold $f @($c.a) --norm perlink `
            --select combo --out $out --epochs 60 2>&1 |
            Tee-Object -FilePath "$logdir\ax210_loso_$($c.tag)_f$f.log"
    }
}
Write-Output "=== DONE ==="
