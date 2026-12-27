"""细粒度判定标签锚点 + 打印官方元信息。

已确认的官方结构 (探针 probe_stride_exact.py / probe_kp_index.py):
  - 窗口 i 覆盖 20 个连续原始帧, 相邻窗口首尾相接 (stride=20 原始帧)
  - 每文件 720 窗口 => 14400 原始帧; 每文件 720 个关键点帧
  - all_keypoints 是"全局帧数组", 按 file_mappings[start_idx] + frame_idx 索引
  - window_to_frame 在文件内步长为 1, 窗口 i 的标签是关键点帧 i

本探针回答: 关键点帧 i 对应窗口内第几帧 (原始帧 20i+a 的 a)?
方法: 用 CSI 帧间运动 m(t) 与骨架帧间运动 p(j) 做互相关, 在 0..19 范围内
      搜索亚窗口精度的偏移 a。
"""
import os
import pickle
import numpy as np

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"

print("--- 官方元信息 ---")
for name in ("config.npz", "metadata.npz"):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        print(f"  {name}: 不存在")
        continue
    z = np.load(p, allow_pickle=True)
    print(f"  {name}:")
    for k in z.files:
        v = z[k]
        s = str(v)
        print(f"    {k:<24} shape={getattr(v, 'shape', '')}  {s[:120]}")

fi = np.load(os.path.join(D, "file_info.npz"), allow_pickle=True)
print(f"  file_info.npz keys: {fi.files}")
for k in fi.files:
    v = fi[k]
    print(f"    {k:<20} shape={v.shape}  {str(v.ravel()[:3])[:110]}")

print("\n--- 亚窗口精度锚点搜索 ---")
csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
kp = np.load(os.path.join(D, "all_keypoints.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
w2f = win["window_to_file"]
finfo = np.load(os.path.join(D, "file_info.npz"), allow_pickle=True)
kf = list(finfo["keypoints_files"])
mp = pickle.load(open(os.path.join(D, "file_mappings.pkl"), "rb"))

s0 = mp[kf[0]]["start_idx"]
K = np.asarray(kp[s0:s0 + 720])

W = np.asarray(csi[w2f == 0][:720])          # (720, 540, 20)
raw = W.transpose(0, 2, 1).reshape(-1, 540)  # (14400, 540) 重建原始帧序列

cs = raw.mean(axis=1)                       # 每帧平均幅度
m = np.zeros(len(cs))                        # CSI 帧间运动
m[1:] = np.abs(np.diff(cs))

Q = K.mean(axis=1)                           # 骨架质心
p = np.zeros(len(Q))                         # 骨架帧间运动
p[1:] = np.linalg.norm(np.diff(Q, axis=0), axis=1)

# 关键点帧 j 对应原始帧 20j + a  =>  m(20j+a) 应与 p(j) 同步
print("  偏移 a  相关系数      (a=0 表示关键点帧对齐窗口首帧)")
best = None
for a in range(20):
    idx = 20 * np.arange(720) + a
    x = m[idx]
    y = p
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    x = (x - x.mean()) / (x.std() + 1e-9)
    y = (y - y.mean()) / (y.std() + 1e-9)
    r = float((x * y).mean())
    if best is None or r > best[1]:
        best = (a, r)
    print(f"    a={a:>2}  corr={r:+.4f}")
print(f"  => 最佳 a = {best[0]}  corr = {best[1]:+.4f}")

print("\n  参考: a=0 -> 标签锚在窗口首帧; a=19 -> 锚在窗口末帧")
print("  若所有 a 的相关系数都接近 0, 说明该信号无法定锚, 需靠其他依据")
