"""决定性诊断: 动作相对"静止"的运动量对比

上一张表暴露了一个疑点:
    hand_left 的 bout 运动量 0.00161, 它的"静止段" 0.00131 —— 只高 23%
    still   的 bout 运动量 0.00078, 它的"静止段" 0.00068 —— 只高 15%

如果"静止段"本身就不是静止 (人一直在小幅动), 那所有动作的信号都被
埋在"微动"底噪里。

本脚本做三件事:
    1. 每个动作的 bout 运动量 vs 静止文件的运动量 (动作/静止 的对比度)
    2. 逐被试看 (是不是某个被试一直动)
    3. 找出文件内运动量最低的时间段, 看那个时间点的姿态是不是真静止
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

    # --- 1. 每个被试的"静止"文件的运动量基线 ---
    print("[1] 各被试静止文件的运动量 (这是所有动作的对比基准)")
    still_level = {}
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "kps" not in d or canon(os.path.basename(p)) != "still":
            continue
        kp = d["kps"]
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        s = int(os.path.basename(p)[0])
        still_level.setdefault(s, []).append((float(step.mean()), float(step.min()),
                                              float(np.percentile(step, 10)),
                                              float(np.percentile(step, 90))))
    for s in sorted(still_level):
        v = np.array(still_level[s])
        print("  被试%s: 均值 %.5f  最小 %.5f  p10 %.5f  p90 %.5f  (n=%d)"
              % (s, v[:, 0].mean(), v[:, 1].min(), v[:, 2].mean(), v[:, 3].mean(), len(v)))
    base = {s: float(np.mean([x[0] for x in v])) for s, v in still_level.items()}

    # --- 2. 每个动作的 bout 运动量, 除以该被试的静止基线 ---
    print()
    print("[2] 动作运动量 / 该被试静止基线  (>1.5 才算动作信号明显)")
    print("%-12s %9s %9s %9s %8s" % ("动作", "比值", "最小", "最大", "判读"))
    print("-" * 56)
    per_action = {}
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
        s = int(os.path.basename(p)[0])
        bs = bouts(a)
        vals = []
        for b in bs:
            m = (t >= b) & (t < b + blen(a, b))
            if m.sum() > 0:
                vals.append(float(step[m].mean()))
        if vals and s in base:
            per_action.setdefault(a, []).append((np.mean(vals) / base[s], s))

    for a in sorted(per_action):
        v = np.array([x[0] for x in per_action[a]])
        lo, hi = v.min(), v.max()
        verdict = "OK" if lo > 1.5 else ("弱" if lo > 1.2 else "★几乎无对比")
        print("%-12s %9.2f %9.2f %9.2f %8s" % (a, v.mean(), lo, hi, verdict))

    # --- 3. 逐被试 ---
    print()
    print("[3] 逐被试: 抬手类动作的运动量 (hand_left/hand_right/hand_lf/hand_rf/both_hands)")
    hand = ["hand_left", "hand_right", "hand_lf", "hand_rf", "both_hands"]
    for s in sorted(base):
        row = []
        for a in hand:
            vals = [x[0] for x in per_action.get(a, []) if x[1] == s]
            row.append(np.mean(vals) if vals else float("nan"))
        print("  被试%s (静止基线 %.5f): %s" % (s, base[s],
              "  ".join("%s %.2f" % (a[:6], r) for a, r in zip(hand, row))))
    return 0


if __name__ == "__main__":
    main()
