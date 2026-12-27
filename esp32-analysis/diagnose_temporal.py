"""时序聚合对姿态语义的影响 —— 决定降级姿态模型能否支撑动作识别。

关键问题
--------
diagnose_features.py 里 R3(真值语义, 末帧) loso=25.3%,
但加噪 30% 后 R4 只剩 12.8%, 优势消失。

而早先 bout_confound_check.py 的 T3 显示加噪 30% 后仍有 31.5%。
两者矛盾的原因: T3 用了 mean+std 的时序聚合, R3/R4 只用了末帧单帧。

本脚本用真实采集数据 (保留完整关键点序列) 重新验证:
    A 末帧语义 (无聚合)
    B mean+std 聚合语义
    C mean+std + 加噪 30%
并按噪声比例扫描, 找出"聚合能撑住多少噪声"。

这是"降级姿态模型的价值"的决定性实验。
"""
import os
import re
import sys
import glob
import json
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\wiflow-repro\repo")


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


def semantic(pose):
    """(T,15,2) -> (T,10)"""
    sh = pose[:, 2]
    hip = pose[:, 12]
    lh = pose[:, 13]
    rh = pose[:, 14]
    return np.stack([
        np.unwrap(np.arctan2(sh[:, 1] - hip[:, 1], sh[:, 0] - hip[:, 0])),
        np.linalg.norm(sh - hip, axis=1),
        pose[:, :, 0].max(1) - pose[:, :, 0].min(1),
        pose[:, :, 1].max(1) - pose[:, :, 1].min(1),
        hip[:, 1] - np.minimum(lh[:, 1], rh[:, 1]),
        (pose[:, 4, 1] < pose[:, 2, 1]).astype(float),
        (pose[:, 8, 1] < pose[:, 2, 1]).astype(float),
        pose[:, 2, 1] - pose[:, 5, 1],
        np.linalg.norm(pose[:, 4] - pose[:, 8], axis=1),
        np.linalg.norm(pose[:, 13] - pose[:, 14], axis=1),
    ], axis=1)


def build(pattern, win_sec=5.0, stride_sec=1.0):
    rows = []
    for p in sorted(glob.glob(pattern)):
        d = np.load(p, allow_pickle=True)
        if "kps" not in d:
            continue
        kps = d["kps"].astype(np.float64)
        ts = d["ts"].astype(np.float64)
        T = min(len(kps), len(ts))
        kps, ts = kps[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        action = canon(os.path.basename(p))
        if action is None:
            continue
        win = int(round(win_sec * fps))
        stride = max(1, int(round(stride_sec * fps)))
        subj = int(re.match(r"^(\d+)", os.path.basename(p)).group(1))
        for bi, bs in enumerate(bouts(action)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + bout_len(action, bs)) * fps)), T)
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                seg = kps[i0:i0 + win]
                rows.append(dict(kps=seg, action=action, subj=subj,
                                 bout=bi, file=os.path.basename(p)))
                i0 += stride
    return rows


def featurize(rows, mode, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X, Y, S, B, F = [], [], [], [], []
    for r in rows:
        k = r["kps"].copy()
        if noise > 0:
            tl = np.median(np.linalg.norm(k[:, 2] - k[:, 12], axis=1))
            k = k + rng.normal(0, noise * tl, k.shape)
        sem = semantic(k)
        if mode == "last":
            f = sem[-1]
        elif mode == "agg":
            f = np.concatenate([sem.mean(axis=0), sem.std(axis=0)])
        elif mode == "agg_motion":
            v = np.diff(k, axis=0, prepend=k[:1])
            sp = np.linalg.norm(v, axis=2)          # (T,15)
            f = np.concatenate([sem.mean(axis=0), sem.std(axis=0),
                                sp.mean(axis=0), sp.std(axis=0)])
        else:
            raise ValueError(mode)
        X.append(f)
        Y.append(r["action"])
        S.append(r["subj"])
        B.append(r["bout"])
        F.append(r["file"])
    return (np.array(X), np.array(Y), np.array(S), np.array(B), np.array(F))


def knn_acc(X, Y, tr, te, k=5):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
        return float("nan")
    sc = StandardScaler().fit(X[tr])
    kn = KNeighborsClassifier(k).fit(sc.transform(X[tr]), Y[tr])
    return float((kn.predict(sc.transform(X[te])) == Y[te]).mean())


def loso_and_within(X, Y, S, B, F, seed=0):
    """返回 (loso 平均, within_bout 平均)。"""
    # loso
    accs = []
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        accs.append(knn_acc(X, Y, tr, te))
    loso = float(np.nanmean(accs))

    # within_bout: 被试内按 (文件, bout) 分组切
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
            if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                continue
            accs2.append(knn_acc(X, Y, tr, te))
    within = float(np.nanmean(accs2))
    return loso, within


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"D:\WiFi-CSI\usb_camera")
    ap.add_argument("--include-deprecated", action="store_true", default=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pattern = os.path.join(args.data_dir, "*.npz")
    rows = build(pattern)
    dep = os.path.join(args.data_dir, "usb_废弃")
    if os.path.isdir(dep):
        for p in sorted(glob.glob(os.path.join(dep, "1*.npz"))):
            tmp = build(p)
            rows.extend(tmp)
    print("窗口 %d  动作 %d 类  被试 %s"
          % (len(rows), len(set(r["action"] for r in rows)),
             sorted(set(r["subj"] for r in rows))))
    print()

    print("=== 噪声扫描: 时序聚合能撑住多少坐标误差 ===")
    print("%-8s %-10s %12s %14s" % ("聚合方式", "噪声/躯干", "loso", "within_bout"))
    print("-" * 50)
    table = {}
    for mode in ["last", "agg", "agg_motion"]:
        for noise in [0.0, 0.1, 0.2, 0.3, 0.5]:
            X, Y, S, B, F = featurize(rows, mode, noise=noise)
            loso, within = loso_and_within(X, Y, S, B, F)
            table["%s_%.1f" % (mode, noise)] = {"loso": loso, "within_bout": within}
            print("%-8s %-10.1f %11.1f%% %13.1f%%" % (mode, noise, loso * 100, within * 100))
        print()
    print("(随机基线 %.1f%%)" % (100 / 13))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=2, ensure_ascii=False)
        print("已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
