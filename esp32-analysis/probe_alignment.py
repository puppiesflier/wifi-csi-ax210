"""判定官方窗口与帧的对齐方式（起点对齐 / 终点对齐）以及 stride。

三条证据：
  A) csi_windows[i][:, t] 与 csi_windows[j][:, 0] 的最小距离 -> 平移量
  B) CSI 的帧间运动能量 与 关键点的帧间运动能量 的互相关峰值位置
  C) window_to_frame 与实际平移量的一致性
"""
import os
import numpy as np

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"

csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
kp = np.load(os.path.join(D, "all_keypoints.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
w2f = win["window_to_file"]
w2fr = win["window_to_frame"]
finfo = np.load(os.path.join(D, "file_info.npz"), allow_pickle=True)
kf = finfo["keypoints_files"]

print("csi", csi.shape, "kp", kp.shape)

# ---------------- A) 平移量 ----------------
F0 = 30
idx0 = np.where(w2f == 0)[0][:60]
base = np.asarray(csi[idx0])  # (60, 540, 20)
print("\n--- A) 首列互比: 窗口 i 的第 0 帧 vs 窗口 i+k 的第 0 帧 ---")
for k in range(0, 26):
    d = np.abs(base[:len(base) - k, :, 0] - base[k:, :, 0]).mean()
    print(f"  k={k:>2}  mean|diff| = {d:.6f}")

print("\n--- A2) 末列互比: 窗口 i 的第 19 帧 vs 窗口 i+k 的第 19 帧 ---")
for k in range(0, 26):
    d = np.abs(base[:len(base) - k, :, -1] - base[k:, :, -1]).mean()
    print(f"  k={k:>2}  mean|diff| = {d:.6f}")

print("\n--- A3) 末列 vs 首列: 窗口 i 的第 19 帧 vs 窗口 i+k 的第 0 帧 ---")
for k in range(0, 26):
    d = np.abs(base[:len(base) - k, :, -1] - base[k:, :, 0]).mean()
    print(f"  k={k:>2}  mean|diff| = {d:.6f}")

# ---------------- B) 运动互相关 ----------------
print("\n--- B) CSI 运动能量 vs 关键点运动能量的互相关 ---")
import pickle
mp = pickle.load(open(os.path.join(D, "file_mappings.pkl"), "rb"))
s0 = mp[kf[0]]["start_idx"]
frames = np.asarray(kp[s0:s0 + 720])  # (720, 15, 2)

# CSI 运动能量：窗口内相邻时间步的差
e = np.abs(np.diff(np.asarray(csi[idx0]), axis=2)).mean(axis=(1, 2))  # (60,)

# 关键点运动能量：帧 t 与 t+lag 的位移
def kp_motion(lag):
    return np.linalg.norm(frames[lag:] - frames[:-lag], axis=2).mean(axis=1)  # (720-lag,)

best = None
for lag in range(0, 45):
    km = kp_motion(max(lag, 1))
    n = min(len(e), len(km))
    if n < 10:
        continue
    a = e[:n]
    b = km[:n]
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    r = float((a * b).mean())
    if best is None or r > best[1]:
        best = (lag, r)
    if lag % 5 == 0 or lag in (1, 2, 3, 19, 20, 21):
        print(f"  lag={lag:>2}  corr = {r:+.4f}")

print(f"  -> 最佳 lag = {best[0]}  corr = {best[1]:+.4f}")

# ---------------- C) window_to_frame 语义 ----------------
print("\n--- C) window_to_frame 与平移量 ---")
print("  w2fr 在文件内:", w2fr[w2f == 0][:8], "...", w2fr[w2f == 0][-3:])
print("  文件0 的窗口数:", (w2f == 0).sum(), " keypoints 数:", 720)
print("  -> w2fr 步长 1，若它代表窗口起始帧，则窗口 i 覆盖帧 [i, i+19]")
print("  -> 若它代表窗口结束帧，则窗口 i 覆盖帧 [i-19, i]")
