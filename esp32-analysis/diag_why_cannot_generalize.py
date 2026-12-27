"""决定性诊断: 摆位固定的情况下, 跨被试为什么失败?

已排除
------
    * 板子摆位    —— RSSI 同一被试内跨动作几乎不变 (差 < 2 dB)
    * CSI 绝对幅度 —— 各被试都是 10.6~11.1, 没有个体偏移
    * 帧率        —— 被试 2/3/4 都是 14.6~14.9 fps

那差异只可能在**被试自身的身体特征**上 (身高/体型/站姿)。

本实验做一刀切:
    用被试自己的静止数据当"模板", 从 CSI 里减去这个模板,
    相当于消除该被试的静态信道响应 (Static Channel Response, SCR)。
    **这是物理上正确的做法** —— 无线感知的标准流程:
        CSI = SCR (静态, 只跟人和环境有关) + DCR (动态, 跟动作有关)
    动作信息全部在 DCR 里。

对照:
    A 原始 CSI
    B 减去被试自己的静止模板 (自归一化)
    C 只保留 CSI 的时间差分 (去静态分量)

如果 B/C 明显好于 A -> 之前"自归一化"方向对, 只是我实现得不对
(我之前是在窗口内归一化, 而不是在被试层面减模板)。
"""
import os
import re
import sys
import glob
import json
import argparse
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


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


def bouts(action):
    if action in ("walk_fwd", "walk_side", "lie_down"):
        return [25.0, 15.0]
    return [25.0, 15.0, 5.0]


def bout_len(action, bs):
    if action in ("walk_fwd", "walk_side", "lie_down"):
        return 15.0
    return 10.0


def load_all():
    """每个文件 -> (csi 绝对幅度, 动作, 被试, 文件名)"""
    out = []
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]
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
        out.append(dict(csi=csi, t=t, dur=dur, fps=(T - 1) / dur,
                        action=a, subj=int(os.path.basename(p)[0]),
                        file=os.path.basename(p)))
    return out


def template_of(files, subj, use="still"):
    """被试自己的静态模板: 用静止文件 (或全文件均值) 的 CSI 均值。"""
    sel = [f for f in files if f["subj"] == subj]
    if use == "still":
        still = [f for f in sel if f["action"] == "still"]
        if still:
            sel = still
    # 每个文件取中间的 10 秒 (排除动作段, 取相对静止的部分)
    chunks = []
    for f in sel:
        n = len(f["csi"])
        chunks.append(f["csi"][n // 3:n // 3 + int(5 * f["fps"])])
    if not chunks:
        return None
    L = min(len(c) for c in chunks)
    return np.mean(np.concatenate([c[:L] for c in chunks], axis=0), axis=0)


def featurize(f, mode, tmpl=None):
    """一个文件 -> (窗口特征, 动作, 被试, bout, 文件名)"""
    csi = f["csi"]
    t = f["t"]
    fps = f["fps"]
    win = int(round(5.0 * fps))
    stride = max(1, int(round(1.0 * fps)))
    if win < 4 or win > len(csi):
        return None

    if mode == "raw":
        seg_src = csi
    elif mode == "scr":
        # 减去被试自己的静态模板 —— 物理上正确的去 SCR
        seg_src = csi - tmpl[None, :]
    elif mode == "diff":
        seg_src = np.diff(csi, axis=0, prepend=csi[:1])
    elif mode == "scr_norm":
        seg_src = (csi - tmpl[None, :])
        seg_src = seg_src / (np.abs(seg_src).mean(axis=0, keepdims=True) + 1e-6)
    else:
        raise ValueError(mode)

    X, Y, S, B, F = [], [], [], [], []
    for bi, bs in enumerate(bouts(f["action"])):
        b0 = int(round(bs * fps))
        b1 = min(int(round((bs + bout_len(f["action"], bs)) * fps)), len(seg_src))
        if b1 - b0 < win:
            continue
        i0 = b0
        while i0 + win <= b1:
            seg = seg_src[i0:i0 + win]
            X.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0)]))
            Y.append(f["action"])
            S.append(f["subj"])
            B.append(bi)
            F.append(f["file"])
            i0 += stride
    if not X:
        return None
    return np.array(X), np.array(Y), np.array(S), np.array(B), np.array(F)


def knn_acc(X, Y, tr, te, k=5):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
        return float("nan")
    sc = StandardScaler().fit(X[tr])
    kn = KNeighborsClassifier(k).fit(sc.transform(X[tr]), Y[tr])
    return float((kn.predict(sc.transform(X[te])) == Y[te]).mean())


def loso_and_within(X, Y, S, B, F):
    accs = []
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        a = knn_acc(X, Y, tr, te)
        if not np.isnan(a):
            accs.append(a)
    loso = float(np.mean(accs)) if accs else float("nan")

    accs2 = []
    for s0 in sorted(set(S.tolist())):
        idx = np.where(S == s0)[0]
        grp = collections.defaultdict(list)
        for i in idx:
            grp[(F[i], B[i])].append(i)
        for key in sorted(grp.keys()):
            gidx = np.array(grp[key])
            k = max(1, len(gidx) // 3)
            te = gidx[:k]
            tr = np.setdiff1d(idx, te)
            a = knn_acc(X, Y, tr, te)
            if not np.isnan(a):
                accs2.append(a)
    within = float(np.mean(accs2)) if accs2 else float("nan")
    return loso, within


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    files = load_all()
    print("文件 %d 个, 被试 %s" % (len(files), sorted(set(f["subj"] for f in files))))
    print()

    # 每个被试的静态模板
    tmpls = {}
    for s in sorted(set(f["subj"] for f in files)):
        t = template_of(files, s, use="still")
        if t is None:
            t = template_of(files, s, use="all")
        tmpls[s] = t
    print("静态模板已建立 (被试自己的静止信道响应)")
    print()

    modes = [
        ("A 原始 CSI", "raw", False),
        ("B 减被试静止模板 (去SCR)", "scr", True),
        ("C 归一化后减模板", "scr_norm", True),
        ("D 时间差分", "diff", False),
    ]

    print("%-26s %12s %14s" % ("方案", "loso", "within_bout"))
    print("-" * 56)
    table = {}
    for name, mode, need_tmpl in modes:
        Xs, Ys, Ss, Bs, Fs = [], [], [], [], []
        for f in files:
            tmpl = tmpls.get(f["subj"]) if need_tmpl else None
            r = featurize(f, mode, tmpl)
            if r is None:
                continue
            Xs.append(r[0]); Ys.append(r[1]); Ss.append(r[2]); Bs.append(r[3]); Fs.append(r[4])
        X = np.concatenate(Xs); Y = np.concatenate(Ys)
        S = np.concatenate(Ss); B = np.concatenate(Bs); F = np.concatenate(Fs)
        loso, within = loso_and_within(X, Y, S, B, F)
        table[name] = {"loso": loso, "within_bout": within, "n": len(X)}
        print("%-26s %11.1f%% %13.1f%%" % (name, loso * 100, within * 100))
    print("-" * 56)
    print("(随机基线 %.1f%%, 13 类)" % (100 / 13))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=2, ensure_ascii=False)
        print("已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
