"""判定官方滑窗的 stride 与标签锚点。

已确认: 窗口 i 的第 19 列 与 窗口 i+1 的第 0 列 几乎相同 (L2 差 0.0056)
        窗口 i 的第 t 列 与 窗口 i+1 的第 t 列 差 0.088

候选:
  H_A  stride=20 原始帧, 窗口 i = raw[20i : 20i+20]  -> 每文件 14400 原始帧
  H_B  stride=1  原始帧, 窗口 i = raw[i : i+20]      -> 每文件 739 原始帧

判据(精确相等):
  H_B 必有  c19(i) == c18(i+1)  (同一原始帧, 差应为 0)
  H_A 则是  c19(i) != c18(i+1)  (相隔 19 原始帧)
"""
import os
import numpy as np

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"
csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
w2f = win["window_to_file"]

idx = np.where(w2f == 0)[0][:40]
B = np.asarray(csi[idx])                      # (40, 540, 20)

print("--- 精确相等检验 (差应为 0.000000 才算同一原始帧) ---")
pairs = [
    ("c19(i)  vs c18(i+1)", B[:-1, :, 19], B[1:, :, 18]),
    ("c19(i)  vs c19(i+1)", B[:-1, :, 19], B[1:, :, 19]),
    ("c19(i)  vs c0(i+1) ", B[:-1, :, 19], B[1:, :, 0]),
    ("c0(i)   vs c0(i+1) ", B[:-1, :, 0], B[1:, :, 0]),
    ("c0(i)   vs c1(i+1) ", B[:-1, :, 0], B[1:, :, 1]),
]
for name, a, b in pairs:
    d = np.abs(a - b).mean()
    print(f"  {name}: mean|diff| = {d:.8f}")

print("\n--- 窗口内相邻列差 (若窗口内是连续原始帧, 应平滑) ---")
for t in range(19):
    d = np.abs(B[:, :, t + 1] - B[:, :, t]).mean()
    print(f"  c{t:>2} -> c{t+1:<2}  mean|diff| = {d:.8f}")

print("\n--- 重建原始序列后的连续性 ---")
raw = B.transpose(0, 2, 1).reshape(-1, 540)     # 假设 stride=20 拼接
d_all = np.abs(np.diff(raw, axis=0)).mean(axis=1)
within = d_all[np.arange(len(d_all)) % 20 != 19]  # 窗口内部相邻
across = d_all[np.arange(len(d_all)) % 20 == 19]  # 窗口边界
print(f"  窗口内部相邻差 中位 = {np.median(within):.6f}")
print(f"  窗口边界相邻差 中位 = {np.median(across):.6f}")
print("  若两者相近 -> stride=20 拼接正确; 若边界远大 -> 拼接错位")
