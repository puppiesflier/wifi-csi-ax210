"""决定性测试: CSI 到底对人体的运动有反应吗?

前面的结果里最反常的一条:
    静止 vs 运动 二分类: 模型 92.9%, 多数类基线 93.9%  -> 模型不如基线

如果 CSI 真的能反映人体运动, "这个窗口里人动不动" 是最容易学的任务
(比 13 类细分类简单得多)。连这个都学不会, 只有三种可能:

    H1 CSI 对人体运动没反应 (硬件/固件/采集链路问题)
    H2 有反应, 但被某个更大的干扰淹没 (如噪声、AGC、多径漂移)
    H3 反应的形态与标签不匹配 (如动作只在特定时段有反应)

本脚本做三个测试:
    T1 逐文件: CSI 运动能量 与 关键点运动量 的相关性
       (如果相关性 ~0 -> H1)
    T2 静止文件内部: 关键点几乎不动时, CSI 有没有跟着不动?
       (如果 CSI 在静止时剧烈波动 -> H2, 有噪声底)
    T3 三板独立性: 三块板的 CSI 是不是在动同一份数据?
       (如果三板高度相关 -> 采集有问题, 相当于只有一个观测点)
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

    print("=" * 72)
    print("T1: CSI 运动能量 与 关键点运动量 的相关性 (逐文件)")
    print("=" * 72)
    corrs, per_action = [], {}
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        kp = d["kps"]
        ts = d["ts"]
        T = min(len(csi), len(kp), len(ts))
        csi, kp, ts = csi[:T], kp[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue

        # 1 秒桶
        fps = (T - 1) / dur
        nb = int(dur)
        e_csi, e_kp = [], []
        for i in range(nb):
            m = (t >= i) & (t < i + 1)
            if m.sum() < 3:
                continue
            e_csi.append(np.abs(np.diff(csi[m], axis=0)).mean())
            step = np.linalg.norm(np.diff(kp[m], axis=0, prepend=kp[m][:1]), axis=2).mean(axis=1)
            e_kp.append(step.mean())
        if len(e_csi) < 5:
            continue
        e_csi = np.array(e_csi)
        e_kp = np.array(e_kp)
        if e_csi.std() < 1e-9 or e_kp.std() < 1e-12:
            continue
        c = float(np.corrcoef(e_csi, e_kp)[0, 1])
        a = canon(os.path.basename(p))
        corrs.append(c)
        per_action.setdefault(a, []).append(c)
        if len(corrs) <= 8:
            print("  %-18s %-10s 相关 %+.3f" % (os.path.basename(p)[:16], a, c))
    print("  ...")
    print("  全部 %d 个文件: 相关系数均值 %+.3f  中位 %+.3f  |正相关占比 %.0f%%"
          % (len(corrs), np.mean(corrs), np.median(corrs),
             np.mean(np.array(corrs) > 0) * 100))
    print()
    print("  按动作:")
    for a in sorted(per_action):
        v = np.array(per_action[a])
        print("    %-12s 相关均值 %+.3f" % (a, v.mean()))
    print()

    print("=" * 72)
    print("T2: 静止文件内部 —— 人不动时 CSI 在干什么?")
    print("=" * 72)
    print("  (如果静止时 CSI 能量波动和人动时一样大 -> 有噪声底)")
    still_csi, action_csi = [], []
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        ts = d["ts"]
        t = ts - ts[0]
        a = canon(os.path.basename(p))
        if a is None:
            continue
        e = np.abs(np.diff(csi, axis=0)).mean(axis=1)
        # e 比 csi 少一帧, 时间戳取前 len(e) 个
        te = t[:len(e)]
        # 只看动作段
        vals = []
        for b in bouts(a):
            m = (te >= b) & (te < b + blen(a, b))
            if m.sum() > 3:
                vals.append(e[m].mean())
        if not vals:
            continue
        (still_csi if a == "still" else action_csi).append((np.mean(vals), np.std(vals)))
    for tag, lst in [("静止文件", still_csi), ("动作文件", action_csi)]:
        if not lst:
            continue
        v = np.array(lst)
        print("  %-10s n=%2d  CSI 能量均值 %.3f (组内 std %.3f)"
              % (tag, len(v), v[:, 0].mean(), v[:, 1].mean()))
    if still_csi and action_csi:
        s = np.mean([x[0] for x in still_csi])
        a_ = np.mean([x[0] for x in action_csi])
        print("  对比: 动作/静止 = %.3f" % (a_ / s))
    print()

    print("=" * 72)
    print("T3: 三块板是不是在动同一份数据?")
    print("=" * 72)
    print("  (如果三板高度相关, 等于只有一个观测点)")
    for p in files[:6]:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        B = [csi[:, i * 80:i * 80 + 64] for i in range(3)]
        cs = []
        for i in range(3):
            for j in range(i + 1, 3):
                v = [np.corrcoef(B[i][:, k], B[j][:, k])[0, 1]
                     for k in range(64)
                     if B[i][:, k].std() > 1e-9 and B[j][:, k].std() > 1e-9]
                cs.append(np.median(v))
        print("  %-18s 板间中位相关: %s"
              % (os.path.basename(p)[:16], "  ".join("%+.3f" % c for c in cs)))
    print()
    print("  (接近 0 = 三板独立, 正常; 接近 1 = 三板在读同一份数据)")
    return 0


if __name__ == "__main__":
    main()
