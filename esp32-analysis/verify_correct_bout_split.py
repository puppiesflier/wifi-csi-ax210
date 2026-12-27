"""★ 关键修正: bout 时间方向搞反了

发现
----
所有文件的活跃秒段模式高度一致: (6-8), (16-18), (25-27) 三段, 间隔 10 秒。
说明动作实际发生在**第 5 秒 / 第 15 秒 / 第 25 秒**开始, 而不是
"25s 开始做" 那个字面意思 —— 用户说的 "25s 开始做" 是**从结束往回数**
(30s 文件, 距结束 25s = 第 5s)。

我之前按 [25,15,5] 切窗, 切出来的大多是静止段 —— 这就是为什么
所有诊断都显示"CSI 看不见动作"。

本脚本用**数据驱动**的方式找出真实 bout:
    1. 从关键点运动量自动定位每个文件的活跃段 (不依赖任何硬编码协议)
    2. 用真实的活跃段重做 CSI 可分性分析
    3. 对比修正前后的所有指标

这一份是修正后的权威结论。
"""
import glob
import os
import re
import sys
import json
import collections

import numpy as np

sys_path = None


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


def detect_bouts(step, t, dur, min_frac=0.5):
    """数据驱动找活跃段: 运动量超过 75 分位的连续区间。

    返回 [(起始秒, 结束秒), ...]
    """
    thr = np.percentile(step, 75)
    sec = []
    for i in range(int(dur)):
        m = (t >= i) & (t < i + 1)
        if m.sum() > 2 and step[m].mean() > thr:
            sec.append(i)
    if not sec:
        return []
    runs = []
    s = sec[0]
    prev = sec[0]
    for x in sec[1:]:
        if x <= prev + 1:
            prev = x
        else:
            runs.append((s, prev))
            s = x
            prev = x
    runs.append((s, prev))
    # 合并间隔 <= 2 秒的段
    merged = [list(runs[0])]
    for r in runs[1:]:
        if r[0] - merged[-1][1] <= 2:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return [(a, b + 1) for a, b in merged]


def main():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    # ---------- 1. 逐文件找 bout ----------
    print("=" * 72)
    print("1) 数据驱动定位每个文件的活跃段")
    print("=" * 72)
    recs = []
    starts_hist = collections.Counter()
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        a = canon(os.path.basename(p))
        if a is None:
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
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        bouts = detect_bouts(step, t, dur)
        if not bouts:
            continue
        recs.append(dict(path=p, csi=csi, kp=kp, t=t, dur=dur, fps=(T - 1) / dur,
                         action=a, subj=int(os.path.basename(p)[0]), bouts=bouts,
                         file=os.path.basename(p)))
        starts_hist[tuple(b[0] for b in bouts)] += 1
    print("  起始秒组合分布 (前 8):")
    for k, v in starts_hist.most_common(8):
        print("    %-24s %2d 个文件" % (str(k), v))
    print()

    # ---------- 2. 静/动能量比 (用真实 bout) ----------
    print("=" * 72)
    print("2) 动作/静止 能量比 —— 用真实活跃段 vs 真实静止段")
    print("=" * 72)
    ratios = []
    for r in recs:
        e = np.abs(np.diff(r["csi"], axis=0)).mean(axis=1)
        te = r["t"][:len(e)]
        act_v, rest_v = [], []
        for (b0, b1) in r["bouts"]:
            m = (te >= b0) & (te < b1)
            if m.sum() > 2:
                act_v.append(e[m])
        # 静止段 = 所有 bout 之外的
        mask = np.zeros(len(e), bool)
        for (b0, b1) in r["bouts"]:
            mask |= (te >= b0) & (te < b1)
        rest_v = [e[~mask]]
        if not act_v or rest_v[0].sum() < 3:
            continue
        av = np.concatenate(act_v)
        rv = rest_v[0]
        sd = np.sqrt(0.5 * (av.var() + rv.var()))
        ratios.append(dict(file=r["file"], action=r["action"],
                           ratio=float(av.mean() / max(rv.mean(), 1e-9)),
                           d=float((av.mean() - rv.mean()) / sd) if sd > 1e-9 else float("nan"),
                           n_bout=len(r["bouts"])))
    rr = np.array([x["ratio"] for x in ratios])
    dd = np.array([x["d"] for x in ratios])
    print("  全部 %d 个文件: 能量比 均值 %.3f  中位 %.3f  范围 [%.3f, %.3f]"
          % (len(rr), rr.mean(), np.median(rr), rr.min(), rr.max()))
    print("  Cohen's d 均值 %+.3f  中位 %+.3f   (|d|<0.5 的占比 %.0f%%)"
          % (dd.mean(), np.median(dd), np.mean(np.abs(dd) < 0.5) * 100))
    print()
    by_act = collections.defaultdict(list)
    for x in ratios:
        by_act[x["action"]].append(x)
    print("  %-12s %4s %10s %10s" % ("动作", "n", "能量比", "d"))
    print("  " + "-" * 38)
    for a in sorted(by_act):
        v = np.array([x["ratio"] for x in by_act[a]])
        d = np.array([x["d"] for x in by_act[a]])
        print("  %-12s %4d %10.3f %10.3f" % (a, len(v), v.mean(), np.nanmean(d)))
    print()

    # ---------- 3. 用真实 bout 切窗做分类 ----------
    print("=" * 72)
    print("3) 用真实活跃段切窗, 重做 LOSO 分类")
    print("=" * 72)
    Xs, Ys, Ss = [], [], []
    for r in recs:
        csi = r["csi"]
        lo, hi = csi.min(axis=0), csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        real = np.concatenate([amp[:, b * 80:b * 80 + 64] for b in range(3)], axis=1)
        win = int(round(5.0 * r["fps"]))
        stride = max(1, int(round(1.0 * r["fps"])))
        if win < 4 or win > len(real):
            continue
        for (b0, b1) in r["bouts"]:
            i0 = int(round(b0 * r["fps"]))
            i1 = min(int(round(b1 * r["fps"])), len(real))
            if i1 - i0 < win:
                continue
            j = i0
            while j + win <= i1:
                seg = real[j:j + win]
                Xs.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0)]))
                Ys.append(r["action"])
                Ss.append(r["subj"])
                j += stride
    X = np.array(Xs); Y = np.array(Ys); S = np.array(Ss)
    print("  窗口 %d (修正前用错协议时是 640)" % len(X))
    accs = []
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        if len(set(Y[te])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
        accs.append(float((kn.predict(sc.transform(X[te])) == Y[te]).mean()))
    print("  LOSO 准确率 %.1f%%   (修正前 11.1%%, 随机基线 %.1f%%)"
          % (np.mean(accs) * 100, 100 / 13))
    print()

    # ---------- 4. 真值姿态对照 ----------
    print("=" * 72)
    print("4) 对照: 同样切分下, 用真值姿态语义能到多少")
    print("=" * 72)
    sys.path.insert(0, r"D:\WiFi-CSI\wiflow-repro\repo")
    from semantic_features import semantic_features
    Fs = []
    for r in recs:
        kp = r["kp"]
        sem = semantic_features(kp)
        win = int(round(5.0 * r["fps"]))
        stride = max(1, int(round(1.0 * r["fps"])))
        if win < 4 or win > len(kp):
            continue
        for (b0, b1) in r["bouts"]:
            i0 = int(round(b0 * r["fps"]))
            i1 = min(int(round(b1 * r["fps"])), len(kp))
            if i1 - i0 < win:
                continue
            j = i0
            while j + win <= i1:
                s2 = sem[j:j + win]
                Fs.append(np.concatenate([s2.mean(axis=0), s2.std(axis=0)]))
                j += stride
    Fs = np.array(Fs)
    accs2 = []
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S != ts)[0]
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        sc = StandardScaler().fit(Fs[tr])
        kn = KNeighborsClassifier(5).fit(sc.transform(Fs[tr]), Y[tr])
        accs2.append(float((kn.predict(sc.transform(Fs[te])) == Y[te]).mean()))
    print("  真值姿态语义 LOSO %.1f%%  (切分正确性上界)" % (np.mean(accs2) * 100))
    print()
    print("=" * 72)
    print("结论")
    print("=" * 72)
    print("  能量比 (修正切分后): %.3f   [昌乐旧数据 1.31~1.49]" % rr.mean())
    print("  Cohen's d (修正后):  %+.3f  [>0.5 才算可分]" % dd.mean())
    print("  CSI 分类 LOSO:       %.1f%%" % (np.mean(accs) * 100))
    print("  真值姿态 LOSO:      %.1f%%" % (np.mean(accs2) * 100))

    with open(r"D:\WiFi-CSI\wiflow-esp32\runs_action\bout_fix.json", "w",
              encoding="utf-8") as f:
        json.dump({"per_file": ratios, "ratio_mean": float(rr.mean()),
                   "d_mean": float(dd.mean()), "cls_loso": float(np.mean(accs)),
                   "pose_loso": float(np.mean(accs2)),
                   "n_windows": int(len(X))}, f, indent=2, ensure_ascii=False)
    print("\n  已写入 bout_fix.json")
    return 0


if __name__ == "__main__":
    main()
