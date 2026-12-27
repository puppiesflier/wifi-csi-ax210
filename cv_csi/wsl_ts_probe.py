import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/d/WiFi-CSI/cv_csi")
TOOLS = "/mnt/d/WiFi-CSI/AX210_npz_带相位_交付训练机.tar/AX210_npz_带相位_交付训练机/交付_训练机/tools"
sys.path.insert(0, os.path.join(TOOLS, "vendor"))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("cvcc", os.path.join(TOOLS, "cv_csi_collect.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

d = "/mnt/d/WiFi-CSI/cv_csi/cv_csi/3stand"
csi, pha, ts, rssi, meta = m.parse_csi_dir(d)
print("native 帧数:", len(ts))
print("native ts 范围:", ts[0], ts[-1], " 跨度", ts[-1] - ts[0])
print("native fps:", meta["fps_native"])
print("duration_s:", meta["duration_s"])

npz = glob.glob("/mnt/d/WiFi-CSI/AX210_npz_带相位_交付训练机.tar/AX210_npz_带相位_交付训练机/交付_训练机/npz/3stand/*.npz")[0]
z = np.load(npz, allow_pickle=True)
ots = z["ts"]
print("\nnpz 帧数:", len(ots))
print("npz ts 范围:", ots[0], ots[-1], " 跨度", ots[-1] - ots[0])
print("npz ts 步长众数:", np.median(np.diff(ots)))
print("npz ts 是否等间隔:", float(np.abs(np.diff(ots) - 0.05).max()))

# 关键：npz 的 20fps 网格点是否落在 native 帧上
idx = np.searchsorted(ts, ots)
d1 = np.abs(ts[idx] - ots)
print("npz 网格点与 native 帧的最近距离: 中位", float(np.median(d1)), "最大", float(d1.max()))
print("exact 命中率(<1us):", float((d1 < 1e-6).mean()))

# native 帧里有多少落在 npz 覆盖区间内
n_in = int(((ts >= ots[0]) & (ts <= ots[-1])).sum())
print(f"\nnative 帧在 npz 区间内: {n_in} / {len(ts)}  ({n_in/len(ts):.1%})")
print(f"按 275fps 折算, npz 641 帧应覆盖 ~{641*meta['fps_native']/20:.0f} 帧")

# 20fps 重采样是从哪一段网格来的？npz ts 起点是否 == native ts 起点
print("\nnative ts[0] =", ts[0], " npz ts[0] =", ots[0], " 差", ots[0] - ts[0])
print("native ts[-1] =", ts[-1], " npz ts[-1] =", ots[-1], " 差", ots[-1] - ts[-1])
