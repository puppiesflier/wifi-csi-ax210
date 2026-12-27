#!/usr/bin/env python3
"""验证 native npz 的 pose_ts 是否与 20fps npz 的 ts 前缀完全一致。

若一致, 则"按 20Hz 用标签"可以这样实现:
    标签 = 20fps npz 的 kps[nearest_index(pose_ts, ts)]
完全不需要插值, 没有乐观偏差。
"""
import glob
import json
import os

import numpy as np

PKG = r"D:\WiFi-CSI\AX210_交付_训练机(1).tar\AX210_交付_训练机(1)\交付_训练机"
NATIVE = os.path.join(PKG, "npz_native")
FPS20 = os.path.join(PKG, "npz")

dirs = sorted(os.listdir(NATIVE))
bad, ok, nopose = [], 0, []
for d in dirs:
    fn = sorted(glob.glob(os.path.join(NATIVE, d, "*.npz")))
    f2 = sorted(glob.glob(os.path.join(FPS20, d, "*.npz")))
    if not fn or not f2:
        bad.append((d, "缺 npz"))
        continue
    zn = np.load(fn[0], allow_pickle=True)
    z2 = np.load(f2[0], allow_pickle=True)
    meta = json.loads(zn["meta"].item())
    if "pose_ts" not in zn.files:
        nopose.append(d)
        print("%-24s 无 pose_ts (pose_source=%s) csi=%s"
              % (d, meta.get("pose_source"), zn["csi"].shape))
        continue
    pts, ts2 = zn["pose_ts"], z2["ts"]
    n = min(len(pts), len(ts2))
    same = np.allclose(pts[:n], ts2[:n], atol=1e-9)
    diff = float(np.abs(pts[:n] - ts2[:n]).max()) if n else float("nan")
    # native 的 kps 长度与 ts 一致吗
    lenok = len(zn["kps"]) == len(zn["ts"])
    if same and lenok:
        ok += 1
    else:
        bad.append((d, "pose_ts不一致 diff=%.2e len_ok=%s" % (diff, lenok)))
    print("%-24s pose_ts=%5d ts20=%5d same=%-5s diff=%.1e  native.kps行数=%d ts行数=%d %s"
          % (d, len(pts), len(ts2), same, diff, len(zn["kps"]), len(zn["ts"]),
             meta.get("pose_source")))

print("\n一致且长度自洽: %d / %d" % (ok, len(dirs)))
print("无 pose_ts (缺标签): %s" % nopose)
print("不一致: %s" % bad)
