"""关键诊断: CSI 到底反映"变化"还是"姿态"?

上一轮实验出现矛盾:
    bend       信号强度 11.97x  但召回只有 1.9%
    lie_down   信号强度 19.29x  召回 41.5%
信号强度和召回率不成正比。

假设
----
CSI 是**变化检测器**, 不是姿态测量器:
    人保持某个姿势不动 -> CSI 回到静止基线 -> 与"静止"不可区分

如果成立, 那:
    * bend = 弯腰一次 + 保持 -> 5 秒窗口里大部分时间在"保持", 信号被稀释
    * lie_down = 躺下 + 起来 -> 整个窗口都在动, 信号连续

验证方法
--------
对每个动作的 bout, 打印逐秒运动量序列, 看形状:
    尖峰 + 平台  ->  支持假设 (动作是瞬时的)
    持续高值     ->  否定假设

同时算两个指标:
    peak_ratio  = max / mean      (越高越是瞬时脉冲)
    duty        = 运动量 > 0.5*mean 的时间占比 (持续性)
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

    # 逐动作: bout 内运动量的形状
    shapes = {}
    print("=== 各动作 bout 内运动量形状 (逐秒, 被试2/3/4 平均) ===\n")
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "kps" not in d:
            continue
        a = canon(os.path.basename(p))
        if a is None:
            continue
        s = int(os.path.basename(p)[0])
        if s == "1":
            continue
        kp = d["kps"]
        t = d["ts"] - d["ts"][0]
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        fps = (len(kp) - 1) / float(t[-1])
        for bi, bs in enumerate(bouts(a)):
            m = (t >= bs) & (t < bs + blen(a, bs))
            if m.sum() < 5:
                continue
            seg = step[m]
            # 按 1 秒分桶
            nb = int(blen(a, bs))
            per = []
            for i in range(nb):
                mm = (t[m] >= bs + i) & (t[m] < bs + i + 1)
                per.append(float(step[m][mm].mean()) if mm.sum() > 0 else 0.0)
            key = (a, bi)
            shapes.setdefault(key, []).append((np.mean(per), np.max(per) / max(np.mean(per), 1e-9),
                                               float(np.mean(np.array(per) > 0.5 * np.mean(per)))))

    for key in sorted(shapes):
        v = np.array(shapes[key])
        a, bi = key
        # 打印逐秒形状 (第一个样本)
        print("  %-12s bout%d  peak/mean %.2f  duty %.2f" % (a, bi, v[:, 1].mean(), v[:, 2].mean()))

    print()
    print("判读:")
    print("  peak/mean 高 (>2) + duty 低 (<0.5) -> 动作是瞬时脉冲, CSI 只看到变化")
    print("  peak/mean 低 (<1.5) + duty 高 (>0.6) -> 动作是持续状态")

    # 汇总: 召回率 vs 形状指标
    print()
    print("=== 与上一轮召回率对照 ===")
    recall = {"sit_stand": 0.0, "bend": 1.9, "still": 2.5, "squat_stand": 4.5,
              "walk_side": 4.6, "both_hands": 17.5, "walk_fwd": 17.5, "turn": 21.3,
              "lie_down": 41.5}
    sig = {"bend": 11.97, "both_hands": 5.65, "lie_down": 19.29, "sit_stand": 5.23,
           "squat_stand": 9.40, "turn": 4.86, "walk_fwd": 5.19, "walk_side": 12.73}
    rows = []
    for a, r in recall.items():
        keys = [k for k in shapes if k[0] == a]
        if not keys:
            continue
        pr = np.mean([np.array(shapes[k])[:, 1].mean() for k in keys])
        du = np.mean([np.array(shapes[k])[:, 2].mean() for k in keys])
        rows.append((a, r, sig.get(a, 0), pr, du))
    print("%-12s %8s %10s %10s %8s" % ("动作", "召回%", "信号x", "peak/mean", "duty"))
    print("-" * 54)
    for a, r, s, pr, du in sorted(rows, key=lambda x: -x[1]):
        print("%-12s %7.1f%% %9.2f %10.2f %8.2f" % (a, r, s, pr, du))

    # 相关系数
    if len(rows) >= 4:
        arr = np.array([[r, s, pr, du] for _, r, s, pr, du in rows])
        print()
        print("召回率 vs 信号强度   相关系数 %.3f" % np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
        print("召回率 vs peak/mean 相关系数 %.3f" % np.corrcoef(arr[:, 0], arr[:, 2])[0, 1])
        print("召回率 vs duty      相关系数 %.3f" % np.corrcoef(arr[:, 0], arr[:, 3])[0, 1])
    return 0


if __name__ == "__main__":
    main()
