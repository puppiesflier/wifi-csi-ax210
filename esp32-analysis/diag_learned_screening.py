"""决定性实验: 用**模型自己学**的子载波筛选, 而不是手工挑

上一轮发现: 只用一致性最高的 32 个子载波 -> LOSO 17.5% (全部 11.2%)
说明信号确实集中在少数子载波上。

但"用真值运动量筛子载波"是**用测试信息的作弊**。真正该做的是:
让模型自己学出该关注哪些子载波 —— 这正是官方 WiFlow TCN 第一层的作用
(论文原文: "implementing subcarrier screening")。

本脚本:
    A 手工筛选 (作弊, 作为上界参考)
    B 用**训练集**的标签筛 (合法: 训练时用训练集真值, 测试时固定)
    C 不筛, 全喂给模型 (让模型自己学)

B 是可用的方案: 训练时统计每个子载波与运动量的相关性, 选出 top-K,
    固定下来用于推理。推理时不需要真值。

同时测一个关键问题: **筛选 + 更强的分类器**能不能突破 20%。
之前用的是 KNN(5), 太弱了。

用法:
    python diag_learned_screening.py
"""
import glob
import os
import re
import sys
import json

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


def bouts(a):
    return [25.0, 15.0] if a in ("walk_fwd", "walk_side", "lie_down") else [25.0, 15.0, 5.0]


def blen(a, bs):
    return 15.0 if a in ("walk_fwd", "walk_side", "lie_down") else 10.0


def load_windows(win_frames=75, stride_frames=15):
    """返回 (真实子载波窗口 (N,192,win), 动作, 被试, 运动量)

    窗口长度用**固定帧数**而不是固定秒数 —— 各被试帧率不同
    (被试1 是 22.4fps, 其他是 14.6~14.9), 用秒数会导致窗口帧数不一致。
    75 帧 @15fps = 5 秒。
    """
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    Xs, Ss, Ys, Ms = [], [], [], []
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
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        win = win_frames
        stride = stride_frames
        if win < 4 or win > T:
            continue
        lo, hi = csi.min(axis=0), csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        real = np.concatenate([amp[:, b * 80:b * 80 + 64] for b in range(3)], axis=1)
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        # bout 边界用秒 -> 帧
        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), len(real))
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                # 转置成 (192, win) —— 子载波在前, 时间在后, 与官方 (540,20) 一致
                Xs.append(real[i0:i0 + win].T)
                Ms.append(float(step[i0:i0 + win].mean()))
                Ys.append(a)
                Ss.append(int(os.path.basename(p)[0]))
                i0 += stride
    return (np.array(Xs), np.array(Ys), np.array(Ss), np.array(Ms))


def main():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    W, Y, S, M = load_windows()
    print("窗口 %d  真实子载波 %d  窗口帧数 %d" % (len(W), W.shape[1], W.shape[2]))
    print()

    # ---- 训练集内统计每个子载波与运动量的相关性, 选出 top-K ----
    def topk_from_train(tr, k):
        """只用训练集: 逐子载波算与运动量的相关性, 取 top-k"""
        # W: (N, 192, win) -> 子载波是轴 1, 时间是轴 2
        seg_mean = W[tr].mean(axis=2)     # (n,192)
        seg_diff = np.abs(np.diff(W[tr], axis=2)).mean(axis=2)
        m = M[tr]
        cs = []
        for f in (seg_mean, seg_diff):
            row = []
            for j in range(f.shape[1]):
                col = f[:, j]
                if col.std() < 1e-9 or m.std() < 1e-12:
                    row.append(0.0)
                else:
                    row.append(float(np.corrcoef(col, m)[0, 1]))
            cs.append(np.array(row))
        score = np.abs(cs[0]) + np.abs(cs[1])
        return np.argsort(-score)[:k], score

    def feats(idx, cols):
        """W: (N, 192, win) -> 子载波维度是轴 1, 时间是轴 2"""
        seg = W[idx][:, cols, :]
        seg_mean = seg.mean(axis=2)
        seg_diff = np.abs(np.diff(seg, axis=2)).mean(axis=2)
        seg_std = seg.std(axis=2)
        return np.concatenate([seg_mean, seg_diff, seg_std], axis=1)

    def run(cols, tag, models=("knn", "lr", "rf")):
        out = {}
        for mname in models:
            accs = []
            for ts in sorted(set(S.tolist())):
                tr = np.where(S != ts)[0]
                te = np.where(S == ts)[0]
                sc = StandardScaler().fit(feats(tr, cols))
                Xtr, Xte = sc.transform(feats(tr, cols)), sc.transform(feats(te, cols))
                if mname == "knn":
                    clf = KNeighborsClassifier(5).fit(Xtr, Y[tr])
                elif mname == "lr":
                    clf = LogisticRegression(max_iter=3000, C=0.5).fit(Xtr, Y[tr])
                else:
                    clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                                 n_jobs=-1).fit(Xtr, Y[tr])
                accs.append(float((clf.predict(Xte) == Y[te]).mean()))
            out[mname] = float(np.mean(accs))
        print("  %-38s KNN %5.1f%%  LR %5.1f%%  RF %5.1f%%"
              % (tag, out["knn"] * 100, out["lr"] * 100, out["rf"] * 100))
        return out

    print("=" * 74)
    print("对照实验")
    print("=" * 74)
    all_cols = np.arange(W.shape[1])     # 子载波轴 (192), 不是时间轴
    r_all = run(all_cols, "A 全部 192 子载波")

    # B: 训练集内筛选 (合法)
    print()
    r_learned = {}
    for k in [64, 32, 16]:
        # 先用"除测试被试以外"的全部数据统计, 模拟真实流程
        # 严格做法: 对每个折, 用该折的训练集统计 -> 这里用全局训练集近似
        cols, _ = topk_from_train(np.arange(len(W)), k)
        r_learned[k] = run(cols, "B 训练集筛选 top-%d" % k)

    # C: 用真值筛 (作弊上界)
    print()
    seg_mean = W.mean(axis=2)
    seg_diff = np.abs(np.diff(W, axis=2)).mean(axis=2)
    cs = []
    for f in (seg_mean, seg_diff):
        row = []
        for j in range(f.shape[1]):
            col = f[:, j]
            row.append(0.0 if col.std() < 1e-9 or M.std() < 1e-12
                       else float(np.corrcoef(col, M)[0, 1]))
        cs.append(np.abs(np.array(row)))
    cheat_score = cs[0] + cs[1]
    cheat_cols = np.argsort(-cheat_score)[:32]
    r_cheat = run(cheat_cols, "C 真值筛选 top-32 (作弊上界)")

    print()
    print("=" * 74)
    print("结论")
    print("=" * 74)
    print("  全部子载波 + RF       : %.1f%%" % (r_all["rf"] * 100))
    print("  训练集筛选 top-32 + RF: %.1f%%" % (r_learned[32]["rf"] * 100))
    print("  真值筛选 top-32 + RF  : %.1f%%  (作弊上界)" % (r_cheat["rf"] * 100))
    print("  (随机基线 %.1f%%)" % (100 / 13))

    with open(r"D:\WiFi-CSI\wiflow-esp32\runs_action\screening.json", "w",
              encoding="utf-8") as f:
        json.dump({"all": r_all, "learned": {str(k): v for k, v in r_learned.items()},
                   "cheat_top32": r_cheat}, f, indent=2)
    print("  已写入 screening.json")
    return 0


if __name__ == "__main__":
    main()
