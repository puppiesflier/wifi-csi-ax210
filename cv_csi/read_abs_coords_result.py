#!/usr/bin/env python3
"""读 ax210_pose_train.py (绝对坐标+增广+中心对齐PCK) 的结果, 与我的口径对照。"""
import glob
import json
import os.path as osp

import numpy as np

OUT = r"D:\WiFi-CSI\results\ax210_g3"

for f in sorted(glob.glob(osp.join(OUT, "*.npz"))):
    z = np.load(f, allow_pickle=True)
    print("=" * 88)
    print("文件: %s" % osp.basename(f))
    print("  keys: %s" % z.files)
    print("  feat = %s" % (z["feat"] if "feat" in z.files else "?"))
    print("  窗口数: %d" % len(z["pred"]))
    for k in ("pck_all", "pck_center", "pck_mov"):
        if k in z.files:
            print("  %-12s = %.4f" % (k, float(z[k])))

    pred = np.asarray(z["pred"]).reshape(-1, 15, 2)
    Y = np.asarray(z["Y"]).reshape(-1, 15, 2)
    M = z["M"]
    act = z["action"]
    mean_pose = np.asarray(z["train_mean"]).reshape(15, 2)

    def pck20(p, t):
        torso = np.linalg.norm(t[:, 2] - t[:, 12], axis=1)
        d = np.linalg.norm(p - t, axis=2)
        return float((d / np.maximum(torso[:, None], 1e-9) < 0.2).mean())

    def align_center(p, t):
        return p - p[:, 8:9, :] + t[:, 8:9, :]

    const = np.tile(mean_pose[None], (len(Y), 1, 1))
    print("\n  --- 重新计算 (确认脚本口径) ---")
    print("  绝对 PCK@20      模型 %.4f | 常数基线 %.4f"
          % (pck20(pred, Y), pck20(const, Y)))
    print("  中心对齐 PCK@20  模型 %.4f | 常数基线 %.4f"
          % (pck20(align_center(pred, Y), Y),
             pck20(align_center(const, Y), Y)))

    # 在动帧
    thr = np.percentile(M, 70)
    mv = M > thr
    print("  在动帧 PCK@20    模型 %.4f | 常数基线 %.4f  (n=%d/%d)"
          % (pck20(pred[mv], Y[mv]), pck20(const[mv], Y[mv]), mv.sum(), len(Y)))

    # 离散度
    dev_p = float(np.linalg.norm(pred - mean_pose[None], axis=2).mean())
    dev_c = float(np.linalg.norm(const - mean_pose[None], axis=2).mean())
    print("  偏离常数幅度     模型 %.4f | 常数 %.4f  (比值 %.3f)"
          % (dev_p, dev_c, dev_p / max(dev_c, 1e-9)))

    # 逐动作 (中心对齐)
    print("\n  --- 逐动作 (中心对齐 PCK@20) ---")
    print("    %-22s %8s %8s %6s" % ("动作", "模型", "基线", "n"))
    idx_a = {}
    for i, a in enumerate(act):
        idx_a.setdefault(str(a), []).append(i)
    wins = []
    for a in sorted(idx_a):
        ii = np.array(idx_a[a])
        m = pck20(align_center(pred[ii], Y[ii]), Y[ii])
        b = pck20(align_center(const[ii], Y[ii]), Y[ii])
        wins.append(m > b)
        print("    %-22s %7.2f%% %7.2f%% %6d%s"
              % (a, m * 100, b * 100, len(ii), "  <-- 超基线" if m > b else ""))
    print("    超过基线的动作数: %d / %d" % (sum(wins), len(wins)))

    # 绝对坐标口径下的 PCK@20 vs 我的 canonical 口径
    print("\n  --- 与我的口径对比 ---")
    print("  我的 canonical 归一化坐标: test PCK@20 = 0.28~0.35 (4 种子), 常数基线 0.7127")
    print("  本脚本(绝对坐标)          : 绝对 %.4f | 中心对齐 %.4f | 常数基线 %.4f"
          % (pck20(pred, Y), pck20(align_center(pred, Y), Y), pck20(const, Y)))
