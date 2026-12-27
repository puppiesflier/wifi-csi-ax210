"""决定性测试: 人体运动信号是否藏在个别子载波里?

背景
----
KNN 在 mean/std/diff 这类聚合特征上只有 11.1%, 而真值姿态语义有 53.2%。
说明: 姿态能区分动作, 但 CSI 的聚合特征里没有那个信息。

两种可能:
    P1 信号根本不在 CSI 里 (人体对信道的扰动被噪声淹没)
    P2 信号在 CSI 里, 但被聚合操作抹掉了

区分方法: **逐子载波**算它与真实运动量的相关性。
    如果有相当比例的子载波相关性显著 (|r| > 0.3),
    说明信号是存在的, 只是需要"选对子载波"而不是"聚合"。

    这正是官方 WiFlow 的 TCN 第一层在做的事 —— 论文原文:
    "we employ progressive channel compression, simultaneously extracting
     temporal features and implementing **subcarrier screening**"

也就是说: 官方模型自己就承认"不是所有子载波都有效, 要筛"。
我之前用 mean/std 把所有子载波平等对待, 可能正好抹掉了这个结构。

本脚本:
    T1 逐子载波与真实运动量的相关性分布
    T2 只用"高相关子载波"做特征, 看分类准确率
    T3 用相位差 (如果能拿到) — 这里先只测幅度
"""
import glob
import os
import re
import sys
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


def main():
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    # ---------------- T1: 逐子载波相关性 ----------------
    print("=" * 74)
    print("T1: 逐子载波与真实运动量的相关性 (192 个真实子载波)")
    print("=" * 74)
    all_corr = []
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
        fps = (T - 1) / dur

        # 1 秒桶: CSI 能量 vs 关键点运动量
        # 只取每板真实 64 维 (去掉 tile 冗余), 重排成 (T, 192)
        real = np.concatenate([csi[:, b * 80:b * 80 + 64] for b in range(3)], axis=1)
        nb = int(dur)
        ec, ek = [], []
        for i in range(nb):
            m = (t >= i) & (t < i + 1)
            if m.sum() < 4:
                continue
            ec.append(np.abs(np.diff(real[m], axis=0)).mean(axis=0))   # (192,) 每子载波
            step = np.linalg.norm(np.diff(kp[m], axis=0, prepend=kp[m][:1]), axis=2).mean(axis=1)
            ek.append(step.mean())
        if len(ec) < 6:
            continue
        ec = np.array(ec)      # (nb, 192)
        ek = np.array(ek)
        if ek.std() < 1e-12:
            continue
        # 逐子载波相关
        cs = []
        for k in range(ec.shape[1]):
            col = ec[:, k]
            if col.std() < 1e-9:
                cs.append(np.nan)
            else:
                cs.append(np.corrcoef(col, ek)[0, 1])
        all_corr.append(cs)

    C = np.array(all_corr)     # (n_files, 192)
    print("  文件 %d 个, 192 个真实子载波" % len(C))
    print("  |r| 分布: >0.3 占 %.1f%%   >0.5 占 %.1f%%   >0.7 占 %.1f%%"
          % (np.nanmean(np.abs(C) > 0.3) * 100,
             np.nanmean(np.abs(C) > 0.5) * 100,
             np.nanmean(np.abs(C) > 0.7) * 100))
    print("  最大 |r| 中位数: %.3f   平均 |r|: %.3f"
          % (np.nanmedian(np.nanmax(np.abs(C), axis=1)), np.nanmean(np.abs(C))))
    # 每个子载波在多少文件里高相关
    consistent = np.nanmean(np.abs(C) > 0.3, axis=0)
    print("  在 >=50%% 文件里都高相关的子载波: %d 个" % (consistent >= 0.5).sum())
    print("  在 >=30%% 文件里都高相关的子载波: %d 个" % (consistent >= 0.3).sum())
    print()

    # ---------------- T2: 用最相关子载波做特征 ----------------
    print("=" * 74)
    print("T2: 只用'高相关子载波' (按 T1 的一致性排序) 做分类")
    print("=" * 74)
    rank = np.argsort(-consistent)      # 一致性最高的子载波排前面

    Xs, Ys, Ss = [], [], []
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        a = canon(os.path.basename(p))
        if a is None:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        ts = d["ts"].astype(np.float64)
        T = min(len(csi), len(ts))
        csi, ts = csi[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        win = int(round(5.0 * fps))
        stride = max(1, int(round(1.0 * fps)))
        if win < 4 or win > T:
            continue
        lo, hi = csi.min(axis=0), csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        # 只取真实 64 维/板, 重排成 (T, 192)
        real = np.concatenate([amp[:, b * 80:b * 80 + 64] for b in range(3)], axis=1)
        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), len(real))
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                seg = real[i0:i0 + win]
                Xs.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0)]))
                Ys.append(a)
                Ss.append(int(os.path.basename(p)[0]))
                i0 += stride
    X = np.array(Xs); Y = np.array(Ys); S = np.array(Ss)
    print("  窗口 %d" % len(X))

    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    def loso(Xd, tag):
        accs = []
        for ts in sorted(set(S.tolist())):
            tr = np.where(S != ts)[0]
            te = np.where(S == ts)[0]
            sc = StandardScaler().fit(Xd[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(Xd[tr]), Y[tr])
            accs.append(float((kn.predict(sc.transform(Xd[te])) == Y[te]).mean()))
        a = float(np.mean(accs))
        print("  %-40s LOSO %5.1f%%" % (tag, a * 100))
        return a

    r_all = loso(X, "全部 192 子载波 (mean+std)")
    for k in [32, 16, 8]:
        # X 的列布局: [mean(192) | std(192)], 索引 192+i 是 mean, 192+i+192 是 std
        cols = np.concatenate([rank[:k], 192 + rank[:k]])
        r = loso(X[:, cols], "只用一致性最高的 %d 个子载波" % k)
        if k == 16:
            best_k = r
    print()
    print("  (随机基线 %.1f%%)" % (100 / 13))

    with open(r"D:\WiFi-CSI\wiflow-esp32\runs_action\subcarrier_signal.json", "w",
              encoding="utf-8") as f:
        json.dump({"high_corr_ratio": float(np.nanmean(np.abs(C) > 0.3)),
                   "consistent_subcarriers": int((consistent >= 0.5).sum()),
                   "loso_all": r_all, "loso_top16": best_k,
                   "rank": rank.tolist()}, f, indent=2)
    print("  已写入 subcarrier_signal.json")
    return 0


if __name__ == "__main__":
    main()
