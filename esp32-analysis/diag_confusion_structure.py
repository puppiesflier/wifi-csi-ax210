"""最后一步诊断: 模型到底把什么认成了什么?

前面所有"信号强度/形状"指标与召回率的相关性都很弱 (0.48 / -0.04 / -0.02),
说明单类特征解释不了跨被试失败。

换一个角度: 看**混淆矩阵的结构**。
如果模型把 A 认成 B, 而 A 和 B 在物理上确实相似 (比如都只是"手臂移动"),
那说明 CSI 只能分辨"大幅度的整体运动", 细节分不出来。
如果混淆是随机的, 说明根本没有可学的信号。

同时算一个关键对照: **被试内**的混淆矩阵。
    被试内能分清楚吗? -> 能, 说明信号在, 是"跨被试"这个维度出的问题
    被试内也分不清     -> 说明信号本身就不够
"""
import glob
import os
import re
import json
import collections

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


def build(win_sec=5.0, stride_sec=1.0):
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]
    X, Y, S, B, F = [], [], [], [], []
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        a = canon(os.path.basename(p))
        if a is None:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        ts = np.asarray(d["ts"], dtype=np.float64)
        T = min(len(csi), len(ts))
        csi, ts = csi[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        win = int(round(win_sec * fps))
        stride = max(1, int(round(stride_sec * fps)))
        if win < 4 or win > len(csi):
            continue
        lo = csi.min(axis=0)
        hi = csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), len(amp))
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                seg = amp[i0:i0 + win]
                X.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0),
                                         np.abs(np.diff(seg, axis=0)).mean(axis=0)]))
                Y.append(a)
                S.append(int(os.path.basename(p)[0]))
                B.append(bi)
                F.append(os.path.basename(p))
                i0 += stride
    return (np.array(X), np.array(Y), np.array(S), np.array(B), np.array(F))


def main():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    X, Y, S, B, F = build()
    print("窗口 %d" % len(X))

    # ---- 被试内: 按 bout 分组切 ----
    print("\n=== 被试内 (按 bout 切, 无同 bout 泄漏) ===")
    cm_in = collections.defaultdict(lambda: collections.Counter())
    accs = []
    for s0 in sorted(set(S.tolist())):
        idx = np.where(S == s0)[0]
        grp = collections.defaultdict(list)
        for i in idx:
            grp[(F[i], B[i])].append(i)
        for key in sorted(grp.keys()):
            g = np.array(grp[key])
            k = max(1, len(g) // 3)
            te, tr = g[:k], np.setdiff1d(idx, g[:k])
            if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            pred = kn.predict(sc.transform(X[te]))
            accs.append(float((pred == Y[te]).mean()))
            for t, pr in zip(Y[te], pred):
                cm_in[t][pr] += 1
    print("  准确率 %.1f%%  (随机 %.1f%%)" % (np.mean(accs) * 100, 100 / 13))

    # ---- 跨被试 ----
    print("\n=== 跨被试 LOSO ===")
    cm_out = collections.defaultdict(lambda: collections.Counter())
    accs2 = []
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        sc = StandardScaler().fit(X[tr])
        kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
        pred = kn.predict(sc.transform(X[te]))
        accs2.append(float((pred == Y[te]).mean()))
        for t, pr in zip(Y[te], pred):
            cm_out[t][pr] += 1
    print("  准确率 %.1f%%  (随机 %.1f%%)" % (np.mean(accs2) * 100, 100 / 13))

    # ---- 混淆结构 ----
    print("\n=== 跨被试混淆: 每个真值类最容易被认成什么 ===")
    for t in sorted(cm_out):
        tot = sum(cm_out[t].values())
        top = cm_out[t].most_common(3)
        s = "  ".join("%s %.0f%%" % (p, c / tot * 100) for p, c in top)
        print("  %-12s -> %s" % (t, s))

    # ---- 关键: 跨被试时, 模型在"大动作"之间的表现 ----
    print("\n=== 大动作组 vs 细动作组 (跨被试) ===")
    BIG = ["lie_down", "walk_side", "walk_fwd", "squat_stand", "bend"]
    SMALL = ["hand_left", "hand_right", "hand_lf", "hand_rf"]
    for name, grp in [("大动作 5 类", BIG), ("抬手 4 类", SMALL)]:
        m = np.isin(Y, grp)
        if len(set(Y[m].tolist())) < 2:
            continue
        # 只在这组内部分类
        accs3 = []
        for ts in sorted(set(S.tolist())):
            tr = np.where(m & (S != ts))[0]
            te = np.where(m & (S == ts))[0]
            if len(set(Y[te])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            accs3.append(float((kn.predict(sc.transform(X[te])) == Y[te]).mean()))
        print("  %-12s %.1f%%  (随机 %.1f%%)"
              % (name, np.mean(accs3) * 100, 100 / len(grp)))

    # ---- 二分类: 静止 vs 运动 ----
    print("\n=== 二分类: 静止 vs 运动 ===")
    for name, keep in [("静止 vs 全部运动", ["still"] + [c for c in set(Y) if c != "still"])]:
        m = np.isin(Y, keep)
        accs4 = []
        for ts in sorted(set(S.tolist())):
            tr = np.where(m & (S != ts))[0]
            te = np.where(m & (S == ts))[0]
            ytr = (Y[tr] == "still").astype(int)
            yte = (Y[te] == "still").astype(int)
            if len(set(yte)) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), ytr)
            accs4.append(float((kn.predict(sc.transform(X[te])) == yte).mean()))
        maj = max((Y[m] == "still").mean(), 1 - (Y[m] == "still").mean())
        print("  %-18s %.1f%%  (多数类基线 %.1f%%)"
              % (name, np.mean(accs4) * 100, maj * 100))
    return 0


if __name__ == "__main__":
    main()
