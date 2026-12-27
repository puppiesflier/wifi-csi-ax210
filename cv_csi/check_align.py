#!/usr/bin/env python3
"""确定交付 native npz 里 kps 的来源与对齐方式。

观察到的结构:
    csi/ts/vis/kps 都是 8814 行 (native 时间轴)
    pose_ts 是 640 行 (原始 20Hz 标签网格的位置)
所以 kps 已经被插值到 native 时间轴, pose_ts 记录的是源网格。

要回答: native.kps 是不是 "用 20fps 版的 kps 按 pose_ts 插值到 ts" 得到的?
"""
import glob
import json
import os

import numpy as np

PKG = r"D:\WiFi-CSI\AX210_交付_训练机(1).tar\AX210_交付_训练机(1)\交付_训练机"
NATIVE = os.path.join(PKG, "npz_native")
FPS20 = os.path.join(PKG, "npz")


def interp_to(ts, pts, vals):
    """线性插值 (side=right), 与采集端 interpolate_pose 同语义。"""
    j = np.clip(np.searchsorted(pts, ts, side="right"), 1, len(pts) - 1)
    t0, t1 = pts[j - 1], pts[j]
    a = np.clip((ts - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
    sh = (len(ts),) + (1,) * (vals.ndim - 1)
    return vals[j - 1] + a.reshape(sh) * (vals[j] - vals[j - 1])


for d in ["3stand", "2sit", "1both_lift", "3lie2"]:
    zn = np.load(sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))[0], allow_pickle=True)
    z2 = np.load(sorted(glob.glob(os.path.join(FPS20, d, "*.npz")))[0], allow_pickle=True)
    ts, pts, kps = zn["ts"], zn["pose_ts"], zn["kps"]
    k2, t2 = z2["kps"], z2["ts"]
    print("=" * 74)
    print("%s  native kps %s | 20fps kps %s | pose_ts %s" % (d, kps.shape, k2.shape, pts.shape))

    # 源标签: 20fps 版的 ts 去掉最后一个点 -> 640 个, 与 pose_ts 等长
    for drop_last in (True, False):
        src_ts = t2[:-1] if drop_last else t2
        src_k = k2[:-1] if drop_last else k2
        if len(src_ts) != len(pts):
            continue
        # 用 src_ts 还是 pose_ts 作为插值横坐标
        for xname, xp in (("pose_ts", pts), ("src_ts", src_ts)):
            if len(xp) != len(src_k):
                continue
            k_interp = interp_to(ts, xp, src_k)
            d = float(np.abs(kps - k_interp).max())
            print("  源=%s 横轴=%-8s max|diff|=%.3e %s"
                  % ("20fps[:-1]" if drop_last else "20fps", xname, d,
                     "<== 完全一致" if d < 1e-6 else ""))

    # 直接检验: native.kps 在 pose_ts 网格点上的取值 == 20fps 的 kps?
    j = np.clip(np.searchsorted(ts, pts), 0, len(ts) - 1)
    d_nn = float(np.abs(kps[j] - k2[:len(pts)]).max())
    print("  native.kps[最近邻到pose_ts] vs 20fps.kps[:640]  max|diff|=%.3e" % d_nn)
