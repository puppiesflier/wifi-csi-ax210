"""判定官方窗口的标签锚点: 标签帧对应窗口内第几帧。

已确认的事实(探针 probe_alignment.py):
    窗口 i 的第 19 列 ≈ 窗口 i+1 的第 0 列  -> 相邻窗口在原始帧上间隔 20 帧
    窗口 i 的第 t 列 vs 窗口 i+1 的第 t 列    -> 原始帧间隔也是 20 帧
  => 官方 stride = 20 (不重叠), 每文件 720 窗口 = 14400 原始帧

本探针重建原始帧时间序列, 再与关键点时间序列做互相关,
峰值偏移即 "标签帧 k 对应窗口内第几帧"。
"""
import os
import pickle
import numpy as np

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"
csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
kp = np.load(os.path.join(D, "all_keypoints.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
w2f = win["window_to_file"]
finfo = np.load(os.path.join(D, "file_info.npz"), allow_pickle=True)
kf = finfo["keypoints_files"]
mp = pickle.load(open(os.path.join(D, "file_mappings.pkl"), "rb"))

# 官方 file_info 里 keypoints_files 的顺序 与 file_mappings.start_idx 的顺序不同,
# all_keypoints 按 start_idx 排布, 所以标签序列要按 start_idx 取
s0 = mp[kf[0]]["start_idx"]
K = np.asarray(kp[s0:s0 + 720])           # (720, 15, 2) 该文件的标签帧序列

NW = 720
W = np.asarray(csi[w2f == 0][:NW])        # (720, 540, 20)
raw = W.transpose(0, 2, 1).reshape(-1, 540)   # (14400, 540) 重建原始帧序列
print("重建原始帧:", raw.shape)

# CSI 原始帧级运动能量
cs = raw.mean(axis=1)                     # (14400,) 每帧平均幅度
D20 = np.abs(np.diff(cs)).reshape(-1)     # 帧间差
Dwin = D20[: (len(D20) // 20) * 20].reshape(-1, 20).mean(axis=1)  # 每窗口内平均运动
Dwin = np.pad(Dwin, (0, len(K) - len(Dwin)), mode="edge")

# 关键点帧级运动能量
Q = K.mean(axis=1)                        # (720, 2)
E = np.linalg.norm(np.diff(Q, axis=0), axis=1)   # (719,)
Ep = np.pad(E, (1, 0), mode="edge")

print("\n偏移(关键点帧)  相关系数")
best = None
for off in range(-40, 41):
    a = Dwin[: len(Ep)]
    b = np.roll(Ep, off)
    if off > 0:
        b[:off] = Ep[0]
    elif off < 0:
        b[off:] = Ep[-1]
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    r = float((a * b).mean())
    if best is None or r > best[1]:
        best = (off, r)
    if off % 4 == 0 or off in (-1, 0, 1, 19, 20):
        print(f"  off={off:>3}  corr={r:+.4f}")
print(f"\n=> 最佳偏移 = {best[0]}  corr={best[1]:+.4f}")

print("\n参考: 若标签锚点在窗口起始帧 -> off 应为 0")
print("      若标签锚点在窗口结束帧 -> off 应为 -19 (窗口内最后一帧比标签晚 19 帧)")
print("      若标签锚点在窗口中间     -> off 应约为 -9/-10")
