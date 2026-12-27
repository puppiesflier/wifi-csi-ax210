"""验证诊断: 抬手类动作幅度不足是否真的是跨被试失败的根因

做法
----
按"动作运动量 / 该被试静止基线"的比值, 把类别分成三档:

    强信号 (比值 >= 4):  lie_down walk_side bend squat_stand both_hands
                         walk_fwd turn sit_stand
    弱信号 (比值 2~4):   hand_left hand_lf hand_rf hand_right
    参照 (比值 ~1):      still

然后做四组消融, 看跨被试准确率怎么变:
    A 全部 13 类
    B 去掉 4 个抬手 (9 类)
    C 去掉 4 个抬手 + 去掉静止 (8 类)
    D 只留强信号 7 类 (无静止)

如果准确率随"去掉弱信号类"显著上升, 就证明诊断成立:
**跨被试失败不是因为模型, 是因为弱信号类别的信噪比不够。**

同时报告一个更实用的指标:
    每类的可分性 = 该类在 LOSO 下的召回率
因为整体准确率会被大类掩盖, 逐类召回率更能说明问题。

用法:
    python verify_ablation_signal.py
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


def bouts(a):
    return [25.0, 15.0] if a in ("walk_fwd", "walk_side", "lie_down") else [25.0, 15.0, 5.0]


def blen(a, bs):
    return 15.0 if a in ("walk_fwd", "walk_side", "lie_down") else 10.0


def load():
    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]
    out = []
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
                        file=os.path.basename(p), path=p))
    return out


def build(files, win_sec=5.0, stride_sec=1.0):
    X, Y, S, B, F = [], [], [], [], []
    for f in files:
        csi = f["csi"]
        fps = f["fps"]
        win = int(round(win_sec * fps))
        stride = max(1, int(round(stride_sec * fps)))
        if win < 4 or win > len(csi):
            continue
        lo = csi.min(axis=0)
        hi = csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        for bi, bs in enumerate(bouts(f["action"])):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(f["action"], bs)) * fps)), len(amp))
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                seg = amp[i0:i0 + win]
                X.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0),
                                         np.abs(np.diff(seg, axis=0)).mean(axis=0)]))
                Y.append(f["action"])
                S.append(f["subj"])
                B.append(bi)
                F.append(f["file"])
                i0 += stride
    return (np.array(X), np.array(Y), np.array(S), np.array(B), np.array(F))


def loso_eval(X, Y, S):
    """LOSO: 返回 (准确率, 逐类召回率 dict)"""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    accs, recalls = [], collections.defaultdict(list)
    for ts in sorted(set(S.tolist())):
        tr = np.where(S != ts)[0]
        te = np.where(S == ts)[0]
        if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
        pred = kn.predict(sc.transform(X[te]))
        accs.append(float((pred == Y[te]).mean()))
        for c in sorted(set(Y[te].tolist())):
            m = Y[te] == c
            if m.sum():
                recalls[c].append(float((pred[m] == c).mean()))
    out = {c: float(np.mean(v)) for c, v in recalls.items()}
    return float(np.mean(accs)) if accs else float("nan"), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\WiFi-CSI\wiflow-esp32\runs_action\ablation_signal.json")
    args = ap.parse_args()

    files = load()
    print("文件 %d 个, 被试 %s" % (len(files), sorted(set(f["subj"] for f in files))))

    # 静止基线
    still = {}
    for f in files:
        if f["action"] != "still":
            continue
        kp = np.load(f["path"], allow_pickle=True)
        step = np.linalg.norm(np.diff(kp["kps"], axis=0, prepend=kp["kps"][:1]), axis=2).mean(axis=1)
        still.setdefault(f["subj"], []).append(float(step.mean()))
    base = {s: float(np.mean(v)) for s, v in still.items()}
    print("静止基线: %s\n" % {s: round(v, 5) for s, v in base.items()})

    X, Y, S, B, F = build(files)
    print("窗口 %d 个\n" % len(X))

    # 每个动作的信号强度
    ratio = {}
    for f in files:
        if f["action"] == "still":
            continue
        d = np.load(f["path"], allow_pickle=True)
        kp = d["kps"]
        t = d["ts"] - d["ts"][0]
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
        vals = []
        for b in bouts(f["action"]):
            m = (t >= b) & (t < b + blen(f["action"], b))
            if m.sum():
                vals.append(float(step[m].mean()))
        if vals and f["subj"] in base:
            ratio.setdefault(f["action"], []).append(np.mean(vals) / base[f["subj"]])

    STRONG = [a for a in ratio if np.mean(ratio[a]) >= 4.0]
    WEAK = [a for a in ratio if np.mean(ratio[a]) < 4.0]
    print("强信号类 (比值>=4): %s" % sorted(STRONG))
    print("弱信号类 (比值<4):  %s" % sorted(WEAK))
    print("  -> " + ", ".join("%s %.2f" % (a, np.mean(ratio[a])) for a in sorted(WEAK)))
    print()

    groups = [
        ("A 全部 13 类", sorted(set(Y.tolist()))),
        ("B 去掉 4 个抬手", [a for a in sorted(set(Y.tolist())) if a not in WEAK]),
        ("C 去抬手 + 去静止", [a for a in sorted(set(Y.tolist()))
                             if a not in WEAK and a != "still"]),
        ("D 只留强信号 (无静止)", [a for a in STRONG]),
    ]

    print("%-24s %8s %12s %10s" % ("配置", "类别数", "LOSO准确率", "随机基线"))
    print("-" * 60)
    table = {}
    for name, keep in groups:
        m = np.isin(Y, keep)
        if len(set(Y[m].tolist())) < 2:
            continue
        acc, rec = loso_eval(X[m], Y[m], S[m])
        table[name] = {"acc": acc, "classes": keep, "n": int(m.sum()),
                       "per_class_recall": rec}
        print("%-24s %8d %11.1f%% %9.1f%%"
              % (name, len(keep), acc * 100, 100 / len(keep)))
    print("-" * 60)
    print()

    # 逐类召回率 (关键证据)
    print("=== 逐类召回率 (B 配置: 去掉 4 个抬手) ===")
    if "B 去掉 4 个抬手" in table:
        rec = table["B 去掉 4 个抬手"]["per_class_recall"]
        for c in sorted(rec, key=lambda x: rec[x]):
            r = np.mean(ratio[c]) if c in ratio else 1.0
            print("  %-12s 召回 %5.1f%%   信号强度 %.2fx" % (c, rec[c] * 100, r))
    print()
    print("=== 逐类召回率 (A 配置: 全部 13 类) ===")
    if "A 全部 13 类" in table:
        rec = table["A 全部 13 类"]["per_class_recall"]
        for c in sorted(rec, key=lambda x: rec[x]):
            r = np.mean(ratio[c]) if c in ratio else 1.0
            print("  %-12s 召回 %5.1f%%   信号强度 %.2fx" % (c, rec[c] * 100, r))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"table": table,
                   "signal_ratio": {a: float(np.mean(v)) for a, v in ratio.items()},
                   "still_baseline": base}, f, indent=2, ensure_ascii=False)
    print("\n已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
