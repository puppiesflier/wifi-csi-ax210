#!/usr/bin/env python3
"""校验交付包 native npz 的结构, 并确认与 20fps 版的时间轴关系。"""
import glob
import json
import os

import numpy as np

PKG = r"D:\WiFi-CSI\AX210_交付_训练机(1).tar\AX210_交付_训练机(1)\交付_训练机"
NATIVE = os.path.join(PKG, "npz_native")
FPS20 = os.path.join(PKG, "npz")
LOCAL = r"D:\WiFi-CSI\cv_csi\cv_csi"

dirs = sorted(os.listdir(NATIVE))
print("native 目录数:", len(dirs))

print("\n=== 抽样 6 个目录的结构 ===")
for d in ["1bend", "1stand", "2sit", "3lie2", "3squat", "3left_lift"]:
    f = sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))
    if not f:
        print(f"{d}: 缺 npz")
        continue
    z = np.load(f[0], allow_pickle=True)
    meta = json.loads(z["meta"].item())
    print(f"\n--- {d}")
    for k in z.files:
        if k == "meta":
            continue
        print("   %-8s %-16s %s" % (k, str(z[k].shape), z[k].dtype))
    print("   meta:", json.dumps({k: meta[k] for k in sorted(meta)
                                  if k not in ("file_counts",)}, ensure_ascii=False)[:520])

print("\n\n=== 关键一致性: native vs 20fps vs 原始本地 npz ===")
for d in ["3stand", "2sit", "1both_lift"]:
    zn = np.load(sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))[0], allow_pickle=True)
    z2 = np.load(sorted(glob.glob(os.path.join(FPS20, d, "*.npz")))[0], allow_pickle=True)
    loc = sorted(glob.glob(os.path.join(LOCAL, d, "*.npz")))
    zl = np.load(loc[0], allow_pickle=True) if loc else None
    print(f"\n--- {d}")
    print("  native: csi %s ts %s pose_ts %s kps %s"
          % (zn["csi"].shape, zn["ts"].shape,
             zn["pose_ts"].shape if "pose_ts" in zn.files else "无", zn["kps"].shape))
    print("  20fps : csi %s ts %s kps %s" % (z2["csi"].shape, z2["ts"].shape, z2["kps"].shape))
    print("  native ts[0]  =", zn["ts"][0], " 20fps ts[0] =", z2["ts"][0],
          " 差 %.6f" % (zn["ts"][0] - z2["ts"][0]))
    print("  native ts[-1] =", zn["ts"][-1], " 20fps ts[-1]=", z2["ts"][-1],
          " 差 %.3f s" % (zn["ts"][-1] - z2["ts"][-1]))
    if "pose_ts" in zn.files:
        print("  pose_ts[0]=%s pose_ts[-1]=%s (n=%d) 步长中位 %.6f"
              % (zn["pose_ts"][0], zn["pose_ts"][-1], len(zn["pose_ts"]),
                 float(np.median(np.diff(zn["pose_ts"])))))
        # pose_ts 与 20fps 网格: 20fps npz 的 ts 有 641 个点(含末尾一个),
        # pose_ts 是 640 个 —— 比较前 640 个
        n = min(len(zn["pose_ts"]), len(z2["ts"]))
        print("  pose_ts vs 20fps.ts (前%d个) 是否相同: %s  max|diff|=%.2e"
              % (n, bool(np.allclose(zn["pose_ts"][:n], z2["ts"][:n], atol=1e-6)),
                 float(np.abs(zn["pose_ts"][:n] - z2["ts"][:n]).max())))
        # native 的 kps 是插值到 native 时间轴的结果, 应等于按 pose_ts 插值
        j = np.clip(np.searchsorted(zn["pose_ts"], zn["ts"], side="right"),
                    1, len(zn["pose_ts"]) - 1)
        t0, t1 = zn["pose_ts"][j - 1], zn["pose_ts"][j]
        a = np.clip((zn["ts"] - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)[:, None, None]
        kp_interp = zn["kps"][j - 1] + a * (zn["kps"][j] - zn["kps"][j - 1])
        print("  native.kps 是否 == 按 pose_ts 线性插值: %s  max|diff|=%.2e"
              % (bool(np.allclose(kp_interp, zn["kps"], atol=1e-5)),
                 float(np.abs(kp_interp - zn["kps"]).max())))
        # native.kps 与 20fps.kps 在 20fps 网格点上的取值是否一致
        print("  native.vis 非零比例 %.3f | 20fps.vis 非零比例 %.3f"
              % (float((np.asarray(zn["vis"]) > 0).mean()),
                 float((np.asarray(z2["vis"]) > 0).mean())))
    if zl is not None:
        print("  本地原始 npz csi %s | 20fps 交付 vs 本地 csi 相同: %s"
              % (zl["csi"].shape, bool(np.array_equal(z2["csi"], zl["csi"]))))

print("\n\n=== native 帧间隔统计 (抽 5 个目录) ===")
for d in ["1stand", "2sit", "3lie2", "3both_lift", "1front_walk1"]:
    z = np.load(sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))[0], allow_pickle=True)
    dt = np.diff(z["ts"])
    print("  %-14s n=%5d 间隔中位 %.2f ms  p95 %.2f ms  最大 %.2f ms  fps %.1f"
          % (d, len(z["ts"]), float(np.median(dt)) * 1e3,
             float(np.percentile(dt, 95)) * 1e3, float(dt.max()) * 1e3,
             (len(z["ts"]) - 1) / float(z["ts"][-1] - z["ts"][0])))

print("\n\n=== 5 个缺标签目录的实际状态 ===")
for d in ["1bend", "1front_walk2", "2left_and_right_walk1", "3left_lift", "3squat"]:
    zn = np.load(sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))[0], allow_pickle=True)
    meta = json.loads(zn["meta"].item())
    k = np.asarray(zn["kps"], np.float32)
    v = np.asarray(zn["vis"], np.float32)
    print("  %-24s csi %s kps %s 有限标签比例 %.3f  pose_source=%s"
          % (d, zn["csi"].shape, k.shape, float(np.isfinite(k).all(-1).mean()),
             meta.get("pose_source")))
