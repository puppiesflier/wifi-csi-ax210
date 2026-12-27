"""切分正确性验证 —— 直接回答"是不是切分切错了"

核心检查
--------
用**真值姿态**检查每个切出来的窗口:
    1. 窗口末帧的姿态, 是不是真的在做这个动作?
       (bend 窗口的躯干倾角必须明显大于 still 窗口)
    2. 如果切对了, 那么用**真值姿态的单帧语义**做 13 类分类,
       LOSO 准确率应该很高 (这是切分正确性的上界)
    3. 对比: 用**原始时序**而不是统计特征, 准确率差多少
       (我之前用 mean/std/diff 压扁了时间维, 可能丢掉了动作的节奏信息)

第 3 点是我最怀疑的地方: 弯腰和转身在 CSI 上都表现为"躯干重心大范围移动",
区分它们靠的是**时间演化模式**, 而我把 20 帧压成了 3 个统计量。

用法:
    python verify_split_correctness.py
"""
import glob
import os
import re
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\wiflow-repro\repo")

from semantic_features import semantic_features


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\WiFi-CSI\wiflow-esp32\runs_action\split_verify.json")
    args = ap.parse_args()

    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    # ================================================================
    print("=" * 72)
    print("[1] 切分正确性: 窗口末帧的真值姿态, 是否符合该动作")
    print("=" * 72)
    # bend 的判别量是躯干倾角; squat 是髋膝高; walk 是整体位移
    print("%-12s %8s %12s %12s %10s" % ("动作", "窗口数", "躯干倾角", "髋膝高", "身体高"))
    print("-" * 60)
    stats = {}
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        a = canon(os.path.basename(p))
        if a is None:
            continue
        kp = d["kps"].astype(np.float64)
        ts = d["ts"].astype(np.float64)
        T = min(len(kp), len(ts))
        kp, ts = kp[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        win = int(round(5.0 * fps))
        stride = max(1, int(round(1.0 * fps)))
        sem = semantic_features(kp)
        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), T)
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                fr = i0 + win - 1
                s = sem[fr]
                stats.setdefault(a, []).append([s[0], s[4], s[3]])
                i0 += stride
    for a in sorted(stats):
        v = np.array(stats[a])
        print("%-12s %8d %12.4f %12.4f %10.4f"
              % (a, len(v), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()))
    print()
    print("  躯干倾角: bend 应该明显大于 still (弯腰 = 躯干前倾)")
    print("  髋膝高  : squat_stand / lie_down 应该明显不同于 still")
    print()

    # ================================================================
    print("=" * 72)
    print("[2] 切分正确性上界: 用**真值姿态语义**做 13 类 LOSO")
    print("=" * 72)
    # 构造窗口级真值特征: 窗口内语义量的 mean+std (与动作定义最匹配)
    F_sem, Y, S = [], [], []
    Fcsi_stat, Fcsi_raw = [], []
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
        win = int(round(5.0 * fps))
        stride = max(1, int(round(1.0 * fps)))
        if win < 4 or win > T:
            continue
        # 归一化 (官方口径: 逐文件 min-max)
        lo, hi = csi.min(axis=0), csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        sem = semantic_features(kp)
        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), T)
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                # 真值姿态语义: 窗口内 mean+std
                sseg = sem[i0:i0 + win]
                F_sem.append(np.concatenate([sseg.mean(axis=0), sseg.std(axis=0)]))
                # CSI 统计特征 (我之前用的)
                cseg = amp[i0:i0 + win]
                Fcsi_stat.append(np.concatenate([cseg.mean(axis=0), cseg.std(axis=0),
                                                 np.abs(np.diff(cseg, axis=0)).mean(axis=0)]))
                # CSI 原始时序 (保留时间结构) —— 降采样到 10 帧以控维度
                idx = np.linspace(0, win - 1, 10).astype(int)
                Fcsi_raw.append(cseg[idx].reshape(-1))
                Y.append(a)
                S.append(int(os.path.basename(p)[0]))
                i0 += stride
    F_sem = np.array(F_sem); Y = np.array(Y); S = np.array(S)
    Fcsi_stat = np.array(Fcsi_stat); Fcsi_raw = np.array(Fcsi_raw)
    print("  窗口 %d  |  真值语义 %d 维 | CSI统计 %d 维 | CSI原始时序 %d 维"
          % (len(Y), F_sem.shape[1], Fcsi_stat.shape[1], Fcsi_raw.shape[1]))
    print()

    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    def loso(X, tag):
        accs = []
        for ts in sorted(set(S.tolist())):
            tr = np.where(S != ts)[0]
            te = np.where(S == ts)[0]
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            accs.append(float((kn.predict(sc.transform(X[te])) == Y[te]).mean()))
        a = float(np.mean(accs))
        print("  %-34s LOSO %5.1f%%" % (tag, a * 100))
        return a

    r_sem = loso(F_sem, "真值姿态语义 (切分正确性上界)")
    r_stat = loso(Fcsi_stat, "CSI 统计特征 (我之前用的)")
    r_raw = loso(Fcsi_raw, "CSI 原始时序 (保留时间结构)")
    print()
    print("  (随机基线 %.1f%%)" % (100 / 13))
    print()

    # ================================================================
    print("=" * 72)
    print("[3] 结论")
    print("=" * 72)
    if r_sem > 0.5:
        print("  切分正确 (真值语义 LOSO %.1f%%) -> 窗口里的姿态确实在做那个动作" % (r_sem * 100))
    else:
        print("  ★ 切分可能有问题! 真值语义 LOSO 只有 %.1f%%" % (r_sem * 100))
        print("    说明即使直接用真值姿态也分不清 -> 标签或切分有错")
    if r_raw > r_stat * 1.3:
        print("  ★ 原始时序 (%.1f%%) 明显优于统计特征 (%.1f%%)" % (r_raw * 100, r_stat * 100))
        print("    -> 我之前用 mean/std/diff 压扁时间维, 丢掉了动作节奏信息")
    else:
        print("  原始时序 (%.1f%%) vs 统计特征 (%.1f%%): 时间维不是关键" % (r_raw * 100, r_stat * 100))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"truth_semantic_loso": r_sem,
                   "csi_stat_loso": r_stat,
                   "csi_raw_temporal_loso": r_raw,
                   "n_windows": int(len(Y)),
                   "pose_stats": {a: {"n": len(v),
                                       "torso_angle": float(np.mean([x[0] for x in v])),
                                       "hip_over_knee": float(np.mean([x[1] for x in v])),
                                       "body_height": float(np.mean([x[2] for x in v]))}
                                   for a, v in stats.items()}},
                  f, indent=2, ensure_ascii=False)
    print("  已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
