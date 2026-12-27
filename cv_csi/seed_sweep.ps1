$py = "C:\Users\25001\myenv\Scripts\python.exe"
cd d:\WiFi-CSI\cv_csi
foreach ($s in @(42, 7, 123, 2024)) {
    Write-Output "=== seed $s ==="
    & $py -u train_ax210_arm.py --arm A --epochs 80 --bout-align --seed $s `
        > "D:\WiFi-CSI\results\armA_seed$s.log" 2>&1
    Write-Output "seed $s exit=$LASTEXITCODE"
}
Write-Output "ALL DONE"
