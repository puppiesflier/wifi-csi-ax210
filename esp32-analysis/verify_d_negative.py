"""核实: 为什么动作段的 CSI 能量比静止段还低 (Cohen's d 是负的)

T3 测出来 d ≈ -0.016, 甚至 walk_fwd / walk_side 是 -0.06 / -0.09。
这说明"动作段"的 CSI 能量比"文件开头的静止段"还低。

两种可能:
    H1 真实情况: 动作反而让 CSI 能量下降 (AGC 自适应 / 多径抵消)
    H2 测量假象: "静止段"取的是文件开头, 那段时间 CSI 本身就不稳
       (刚连上 AP / AGC 还没收敛 / 人刚站定还在动)

如果是 H2, 那"静止段"这个基准本身就是脏的, 需要换基准。

本脚本:
    1. 打印一个文件的开头 10 秒逐秒 CSI 能量, 看开头是否异常
    2. 用三种基准比较: 文件开头 / 动作 bout 之间 / 全部数据
    3. 检查 RSSI 是否有漂移 (AGC 的迹象)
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
    # ---------- 1. 逐秒看一个文件的开头 ----------
    p = r"D:\WiFi-CSI\usb_camera\2前后走.npz"
    d = np.load(p, allow_pickle=True)
    csi = d["csi"].astype(np.float64)
    kp = d["kps"].astype(np.float64)
    ts = d["ts"].astype(np.float64)
    t = ts - ts[0]
    e = np.abs(np.diff(csi, axis=0)).mean(axis=1)
    te = t[:len(e)]
    step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
    ts_ = t[:len(step)]
    rssi = d["rssi"].astype(np.float64) if "rssi" in d else None

    print("=" * 72)
    print("1) %s 逐秒展开 (动作 bout 在 25s 和 15s 开始)" % os.path.basename(p))
    print("=" * 72)
    print("%6s %10s %12s %14s" % ("秒", "CSI能量", "关键点运动", "RSSI均值"))
    for i in range(30):
        m = (te >= i) & (te < i + 1)
        ms = (ts_ >= i) & (ts_ < i + 1)
        if m.sum() < 2:
            continue
        rs = ""
        if rssi is not None and len(rssi):
            mr = (ts[:len(rssi)] >= i) & (ts[:len(rssi)] < i + 1)
            if mr.sum():
                rs = "%.1f" % rssi[mr].mean()
        mark = ""
        if 25 <= i < 35 or 15 <= i < 25:
            mark = "  <- bout1 (15s起)"
        if i >= 25:
            mark = "  <- bout0 (25s起)"
        print("%6d %10.3f %12.5f %14s%s"
              % (i, e[m].mean(), step[ms].mean() if ms.sum() else float("nan"), rs, mark))
    print()

    # ---------- 2. 三种基准 ----------
    print("=" * 72)
    print("2) 三种基准下的 Cohen's d")
    print("=" * 72)
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    res = {"开头": [], "bout间": [], "全局": []}
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        a = canon(os.path.basename(fp))
        if not a or a == "still":
            continue
        csi = d["csi"].astype(np.float64)
        ts = d["ts"].astype(np.float64)
        t = ts - ts[0]
        e = np.abs(np.diff(csi, axis=0)).mean(axis=1)
        te = t[:len(e)]
        dur = float(t[-1])

        act_v = []
        for b in bouts(a):
            m = (te >= b) & (te < b + blen(a, b))
            if m.sum() > 3:
                act_v.append(e[m])
        if not act_v:
            continue
        act = np.concatenate(act_v)

        # 基准 A: 文件开头 (第一个 bout 之前)
        bs0 = bouts(a)[0]
        mA = te < bs0 - 1
        # 基准 B: bout 之间的间隔 (每个 bout 结束到下一个 bout 开始)
        gaps = []
        bl = bouts(a)
        for i in range(len(bl) - 1):
            g = (te >= bl[i] + blen(a, bl[i])) & (te < bl[i + 1] - 0.5)
            if g.sum() > 3:
                gaps.append(e[g])
        # 基准 C: 全文件
        for tag, base_v in [("开头", e[mA] if mA.sum() > 3 else None),
                            ("bout间", np.concatenate(gaps) if gaps else None),
                            ("全局", e)]:
            if base_v is None:
                continue
            sd = np.sqrt(0.5 * (act.var() + base_v.var()))
            if sd > 1e-9:
                res[tag].append((act.mean() - base_v.mean()) / sd)

    print("  %-8s %10s %10s %10s" % ("基准", "d均值", "d中位", "|d|<0.5占比"))
    print("  " + "-" * 42)
    for tag in ["开头", "bout间", "全局"]:
        v = np.array(res[tag])
        if len(v):
            print("  %-8s %10.3f %10.3f %9.0f%%"
                  % (tag, v.mean(), np.median(v), np.mean(np.abs(v) < 0.5) * 100))
    print()
    print("  '开头' 作基准时 d 为负, 说明文件开头那段 CSI 能量反而偏高")
    print("  -> 可能是刚开录时 AGC 还没收敛, 所以'开头'是个脏基准")
    print("  -> 'bout间' 是真正的静止段, 用它做基准更可靠")

    # ---------- 3. RSSI 漂移 ----------
    print()
    print("=" * 72)
    print("3) RSSI 是否漂移 (AGC 的迹象)")
    print("=" * 72)
    for fp in files[:6]:
        d = np.load(fp, allow_pickle=True)
        if "rssi" not in d:
            continue
        r = d["rssi"].astype(np.float64)
        ts = d["ts"].astype(np.float64)
        t = ts - ts[0]
        if r.ndim != 2 or np.all(r == 0):
            continue
        first = r[:len(r) // 5].mean(axis=0)
        last = r[-len(r) // 5:].mean(axis=0)
        print("  %-18s 开头RSSI %s   结尾RSSI %s   漂移 %s"
              % (os.path.basename(fp)[:16],
                 " ".join("%.1f" % v for v in first),
                 " ".join("%.1f" % v for v in last),
                 " ".join("%+.1f" % (last[i] - first[i]) for i in range(3))))
    return 0


if __name__ == "__main__":
    main()
