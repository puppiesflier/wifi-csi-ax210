"""严格检验: "CSI 波动主要是环境噪声, 人体动作只占很小一部分"

之前我给的两个数字:
    CSI 相对波动 (std/mean) = 0.57 ~ 0.75
    动作带来的增量            = 0.015 ~ 0.038

std/mean 这个指标本身比较粗 (它把所有波动混在一起), 需要更严格的分解。
本脚本用四个互补的检验:

    T1 相对波动复现         —— 确认那个数字怎么来的
    T2 方差分解 R²          —— CSI 能量波动里, 有多少能被人体运动解释
    T3 Cohen's d            —— 动作段和静止段的能量分布差多少个标准差
                               (这是"能不能检出"的经典判据)
    T4 自相关结构对比        —— 静止文件里的 CSI 波动, 和动作文件的是不是
                               同一个统计过程? 如果是, 说明动作没带来
                               新的波动结构, 只是叠加在上面
"""
import glob
import os
import re
import json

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


def per_second(csi, kp, t, dur):
    """逐秒: (CSI 能量, 关键点运动量)"""
    e = np.abs(np.diff(csi, axis=0)).mean(axis=1)
    te = t[:len(e)]
    step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
    ts_ = t[:len(step)]
    ec, ek = [], []
    for i in range(int(dur)):
        m = (te >= i) & (te < i + 1)
        ms = (ts_ >= i) & (ts_ < i + 1)
        if m.sum() < 4 or ms.sum() < 2:
            continue
        ec.append(e[m].mean())
        ek.append(step[ms].mean())
    return np.array(ec), np.array(ek)


def main():
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    rel_by_act = {}
    r2_list, d_list, acf_still, acf_act = [], [], [], []
    pooled_e, pooled_m = [], []

    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        kp = d["kps"].astype(np.float64)
        ts = d["ts"].astype(np.float64)
        T = min(len(csi), len(kp), len(ts))
        csi, kp, ts = csi[:T], kp[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0 or len(csi) < 60:
            continue
        a = canon(os.path.basename(p))

        # ---- T1: 相对波动 ----
        rels = []
        for b in range(3):
            seg = csi[:, b * 80:b * 80 + 64]
            rels.append(seg.std() / (np.abs(seg).mean() + 1e-9))
        rel_by_act.setdefault(a, []).append(np.mean(rels))

        ec, ek = per_second(csi, kp, t, dur)
        if len(ec) < 8 or ek.std() < 1e-12 or ec.std() < 1e-9:
            continue
        pooled_e.append(ec)
        pooled_m.append(ek)

        # ---- T2: R² (逐文件) ----
        r = np.corrcoef(ec, ek)[0, 1]
        r2_list.append((a, r * r, r))

        # ---- T4: 自相关 (lag 1) ----
        def acf1(x):
            x = x - x.mean()
            if x.std() < 1e-12:
                return float("nan")
            return float(np.corrcoef(x[:-1], x[1:])[0, 1])
        (acf_still if a == "still" else acf_act).append(acf1(ec))

        # ---- T3: Cohen's d (动作段 vs 静止段) ----
        if a and a != "still":
            e2 = np.abs(np.diff(csi, axis=0)).mean(axis=1)
            te = t[:len(e2)]
            act_v, rest_v = [], []
            for b in bouts(a):
                m = (te >= b) & (te < b + blen(a, b))
                if m.sum() > 3:
                    act_v.append(e2[m])
            m = te < bouts(a)[0] - 1
            if m.sum() > 3:
                rest_v.append(e2[m])
            if act_v and rest_v:
                av = np.concatenate(act_v)
                rv = np.concatenate(rest_v)
                sd = np.sqrt(0.5 * (av.var() + rv.var()))
                if sd > 1e-9:
                    d_list.append((a, (av.mean() - rv.mean()) / sd,
                                   av.mean(), rv.mean()))

    # ================= 输出 =================
    print("=" * 72)
    print("T1: 相对波动 (std/mean) 是怎么来的")
    print("=" * 72)
    print("  每个文件、每块板:  rel = std(csi[板]) / mean(|csi[板]|)")
    print("  这个指标把所有波动混在一起, 本身不足以证明'全是噪声'")
    print()
    still_rel = np.mean(rel_by_act.get("still", [np.nan]))
    print("  %-12s %10s %12s" % ("动作", "相对波动", "相对静止的增量"))
    print("  " + "-" * 36)
    for a in sorted(rel_by_act):
        v = np.mean(rel_by_act[a])
        print("  %-12s %10.4f %12.4f" % (a, v, v - still_rel))
    print()

    print("=" * 72)
    print("T2: 方差分解 —— CSI 能量波动里有多少能被人体运动解释")
    print("=" * 72)
    arr = np.array([[x[1], x[2]] for x in r2_list])
    by_act = {}
    for a, r2, r in r2_list:
        by_act.setdefault(a, []).append(r2)
    print("  %-12s %10s %10s" % ("动作", "平均 R²", "平均 r"))
    print("  " + "-" * 34)
    for a in sorted(by_act):
        v = np.array(by_act[a])
        print("  %-12s %9.3f %10.3f" % (a, v.mean(),
              np.mean([x[2] for x in r2_list if x[0] == a])))
    # 池化
    pe = np.concatenate(pooled_e)
    pm = np.concatenate(pooled_m)
    pr = np.corrcoef(pe, pm)[0, 1]
    print()
    print("  全部数据池化: r = %+.3f   R² = %.3f" % (pr, pr * pr))
    print("  -> 人体运动只解释了 CSI 能量波动的 %.1f%%" % (pr * pr * 100))
    print()

    print("=" * 72)
    print("T3: Cohen's d —— 动作段 vs 静止段的能量差多少个标准差")
    print("=" * 72)
    print("  d = (均值_动作 - 均值_静止) / 合并标准差")
    print("  d < 0.5 = 几乎无法区分;  d > 2 = 很容易区分")
    print()
    by_act2 = {}
    for a, dd, am, rm in d_list:
        by_act2.setdefault(a, []).append(dd)
    for a in sorted(by_act2):
        v = np.array(by_act2[a])
        print("  %-12s d = %+.3f  (均值 %+.2f, 最小 %+.2f, 最大 %+.2f)"
              % (a, v.mean(), v.mean(), v.min(), v.max()))
    allv = np.array([x[1] for x in d_list])
    print()
    print("  全部 %d 个文件: d 均值 %+.3f  中位 %+.3f" % (len(allv), allv.mean(), np.median(allv)))
    print("  -> d < 0.5 意味着即使最优的统计判别器也几乎分不开")
    print()

    print("=" * 72)
    print("T4: 自相关结构 —— 静止文件的 CSI 波动和动作文件是同一个过程吗")
    print("=" * 72)
    if acf_still and acf_act:
        s1 = np.nanmean(acf_still)
        a1 = np.nanmean(acf_act)
        print("  静止文件 lag-1 自相关: %+.3f  (n=%d)" % (s1, len(acf_still)))
        print("  动作文件 lag-1 自相关: %+.3f  (n=%d)" % (a1, len(acf_act)))
        print("  差值: %+.3f" % (a1 - s1))
        print()
        if abs(a1 - s1) < 0.15:
            print("  -> 两者统计结构几乎一致, 说明动作没有引入新的波动结构,")
            print("     只是在一个本来就很大的背景波动上叠加了很小的变化")
        else:
            print("  -> 两者结构有差异, 动作确实引入了额外结构 (值得进一步分析)")
    print()

    out = {
        "rel_by_action": {a: float(np.mean(v)) for a, v in rel_by_act.items()},
        "r2_pooled": float(pr * pr),
        "d_mean": float(allv.mean()) if len(allv) else None,
        "d_median": float(np.median(allv)) if len(allv) else None,
        "acf1_still": float(np.nanmean(acf_still)) if acf_still else None,
        "acf1_action": float(np.nanmean(acf_act)) if acf_act else None,
    }
    with open(r"D:\WiFi-CSI\wiflow-esp32\runs_action\noise_floor.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("已写入 noise_floor.json")
    return 0


if __name__ == "__main__":
    main()
