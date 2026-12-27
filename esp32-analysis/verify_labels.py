"""验证文件名里的动作标签与文件实际内容是否一致。

如果标签错了 (比如"抬手"文件里其实在静止), 那所有的可分性实验都没有意义。
"""
import glob
import os
import re

import numpy as np


def canon(fn):
    s = re.sub(r"^\d+", "", os.path.splitext(fn)[0])
    for k, v in [("前后走", "walk_fwd"), ("左右走", "walk_side"), ("前后", "walk_fwd"),
                 ("左右", "walk_side"), ("右前抬", "hand_rf"), ("左前抬", "hand_lf"),
                 ("右侧抬", "hand_right"), ("左侧抬", "hand_left"),
                 ("抬双手", "both_hands"), ("双手举", "both_hands"), ("弯腰", "bend"),
                 ("转身", "turn"), ("坐站", "sit_stand"), ("蹲站", "squat_stand"),
                 ("躺下", "lie_down"), ("静止", "still")]:
        if k in s:
            return v
    return None


def bouts(a):
    return [25.0, 15.0] if a in ("walk_fwd", "walk_side", "lie_down") else [25.0, 15.0, 5.0]


def blen(a, bs):
    return 15.0 if a in ("walk_fwd", "walk_side", "lie_down") else 10.0


def main():
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    agg = {}
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "kps" not in d:
            continue
        kp = d["kps"]
        ts = d["ts"]
        a = canon(os.path.basename(p))
        if a is None:
            continue
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        bs = bouts(a)
        vals = []
        for b in bs:
            m = (t >= b) & (t < b + blen(a, b))
            vals.append(float(step[m].mean()) if m.sum() > 0 else float("nan"))
        m = t < bs[0] - 1
        rest = float(step[m].mean()) if m.sum() > 0 else float("nan")
        agg.setdefault(a, []).append(vals + [rest])

    print("%-12s %9s %9s %9s %9s  %s" % ("动作", "bout0", "bout1", "bout2", "静止段", "bouts数"))
    print("-" * 64)
    for a in sorted(agg):
        v = np.array(agg[a], dtype=float)
        m = np.nanmean(v, axis=0)
        nb = len(bouts(a))
        cells = "  ".join("%.5f" % m[i] for i in range(nb))
        print("%-12s %s  %.5f    %d" % (a, cells, m[nb], nb))

    print()
    print("判读: 每个动作的 bout 运动量应该 > 静止段 (说明动作真的被做了)")
    print("      如果某个动作的 bout 值 <= 静止段, 说明标签与内容不符")
    return 0


if __name__ == "__main__":
    main()
