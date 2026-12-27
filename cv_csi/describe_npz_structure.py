#!/usr/bin/env python3
"""详细说明交付包两组 npz 的结构差异。"""
import glob
import json
import os
import os.path as osp

import numpy as np

PKG = r"D:\WiFi-CSI\AX210_交付_训练机(1).tar\AX210_交付_训练机(1)\交付_训练机"
A_ROOT = osp.join(PKG, "npz")          # 20 fps
B_ROOT = osp.join(PKG, "npz_native")   # 原生 ~275 fps


def dump(root, tag, dnames=("3stand", "2sit")):
    print("=" * 92)
    print("### %s  (%s)" % (tag, root))
    print("=" * 92)
    for d in dnames:
        fs = sorted(glob.glob(osp.join(root, d, "*.npz")))
        if not fs:
            print("-- %s: 无 npz" % d)
            continue
        z = np.load(fs[0], allow_pickle=True)
        meta = json.loads(z["meta"].item())
        print("\n-- %s   文件: %s" % (d, osp.basename(fs[0])))
        print("   keys: %s" % z.files)
        for k in z.files:
            if k == "meta":
                continue
            a = z[k]
            extra = ""
            if a.dtype.kind == "f":
                fin = np.isfinite(a).all()
                extra = "finite=%s" % fin
                if a.ndim >= 1 and a.size:
                    extra += " range=[%.4f, %.4f]" % (float(np.nanmin(a)), float(np.nanmax(a)))
            print("     %-8s %-18s %-10s %s" % (k, str(a.shape), str(a.dtype), extra))
        print("   meta:")
        for k in sorted(meta):
            v = meta[k]
            vs = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
            if len(vs) > 90:
                vs = vs[:87] + "..."
            print("     %-26s %s" % (k, vs))
        # 时间轴关系
        ts = z["ts"]
        dt = np.diff(ts)
        print("   时间轴: ts[0]=%.4f ts[-1]=%.4f 跨度 %.2fs | 间隔中位 %.2fms | fps %.1f"
              % (ts[0], ts[-1], ts[-1] - ts[0], float(np.median(dt)) * 1e3,
                 (len(ts) - 1) / float(ts[-1] - ts[0])))
        if "pose_ts" in z.files:
            pts = z["pose_ts"]
            print("   pose_ts: %d 点, 步长中位 %.2fms, 与 ts 的重叠 %.1f%%"
                  % (len(pts), float(np.median(np.diff(pts))) * 1e3,
                     float(((pts >= ts[0]) & (pts <= ts[-1])).mean()) * 100))
    return


dump(A_ROOT, "交付 A: npz/  (20 fps)")
dump(B_ROOT, "交付 B: npz_native/  (原生 ~275 fps)")

# ---- 逐字段对照 ----
print("\n" + "=" * 92)
print("### 同一目录 (3stand) 逐字段对照")
print("=" * 92)
za = np.load(sorted(glob.glob(osp.join(A_ROOT, "3stand", "*.npz")))[0], allow_pickle=True)
zb = np.load(sorted(glob.glob(osp.join(B_ROOT, "3stand", "*.npz")))[0], allow_pickle=True)
ma = json.loads(za["meta"].item())
mb = json.loads(zb["meta"].item())

print("\n%-28s %-26s %-26s" % ("字段", "A: npz/ (20fps)", "B: npz_native/ (275fps)"))
print("-" * 84)
rows = [
    ("csi", "csi", None),
    ("phase", "phase", None),
    ("ts (CSI 时间轴)", "ts", None),
    ("kps (标签)", "kps", None),
    ("vis (标签可见度)", "vis", None),
    ("rssi", "rssi", None),
    ("pose_ts (标签时间轴)", None, "pose_ts"),
]
for label, ka, kb in rows:
    va = str(za[ka].shape) if ka and ka in za.files else "无"
    vb = str(zb[kb].shape) if kb and kb in zb.files else (
        str(zb[ka].shape) if ka and ka in zb.files else "无")
    print("%-28s %-26s %-26s" % (label, va, vb))

print("\n%-26s %-28s %-28s" % ("meta 字段", "A", "B"))
print("-" * 86)
for k in sorted(set(ma) | set(mb)):
    va = json.dumps(ma.get(k, "<无>"), ensure_ascii=False)
    vb = json.dumps(mb.get(k, "<无>"), ensure_ascii=False)
    flag = "" if va == vb else "  <-- 不同"
    print("%-26s %-28s %-28s%s" % (k, va[:28], vb[:28], flag))

# ---- 关键: B 的标签是怎么来的 ----
print("\n" + "=" * 92)
print("### B 的标签来源核验: native.kps 是否 = 20fps 标签按 pose_ts 插值")
print("=" * 92)
pts, ts = zb["pose_ts"], zb["ts"]
kps_b = zb["kps"]
kps_a = za["kps"]
print("A: csi %s kps %s" % (za["csi"].shape, kps_a.shape))
print("B: csi %s kps %s pose_ts %s" % (zb["csi"].shape, kps_b.shape, pts.shape))
# 用 A 的标签按 pose_ts 插值到 B 的 ts
j = np.clip(np.searchsorted(pts, ts, side="right"), 1, len(pts) - 1)
t0, t1 = pts[j - 1], pts[j]
a = np.clip((ts - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)[:, None, None]
interp = kps_a[j - 1] + a * (kps_a[j] - kps_a[j - 1])
print("  插值结果 vs B 自带 kps: max|diff| = %.3e" % float(np.abs(interp - kps_b).max()))
print("  (A 的 ts 与 B 的 pose_ts 前缀是否相同: %s)"
      % bool(np.allclose(pts[:min(len(pts), len(za['ts']))],
                         za["ts"][:min(len(pts), len(za['ts']))], atol=1e-9)))
