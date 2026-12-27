"""逐板贡献度诊断 —— 为"场地怎么布置"提供依据

新信息: 采集在实验室, 旁边有桌子/椅子/显示器, 且**三块板高度不一致**
(有的在桌上, 有的在地上)。

这会影响两件事:
    1. 天线高度不同 -> 人体反射路径长度不同 -> 各板对人的敏感度不同
    2. 周围金属杂物 -> 静态多径抬高噪声底

本脚本测:
    T1 每块板的 RSSI (离路由器多远)
    T2 每块板对真实运动量的敏感度 (逐子载波相关的均值)
    T3 每块板单独做动作分类的 LOSO 准确率
    T4 三板组合 vs 单板

结论直接决定手册里"板子怎么放"。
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


def main():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    files = sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\*.npz"))
    files += [p for p in sorted(glob.glob(r"D:\WiFi-CSI\usb_camera\usb_废弃\1*.npz"))
              if not os.path.basename(p).startswith("cv_")]

    # ---- T1: RSSI ----
    print("=" * 72)
    print("T1: 各板 RSSI (dBm) —— 反映板到路由器的距离/遮挡")
    print("=" * 72)
    rssi_all = []
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "rssi" not in d:
            continue
        r = np.asarray(d["rssi"], dtype=np.float64)
        if r.ndim != 2 or r.shape[1] != 3 or np.all(r == 0):
            continue
        rssi_all.append(r.mean(axis=0))
    if rssi_all:
        R = np.array(rssi_all)
        print("  板0 均值 %.1f (std %.1f)" % (R[:, 0].mean(), R[:, 0].std()))
        print("  板1 均值 %.1f (std %.1f)" % (R[:, 1].mean(), R[:, 1].std()))
        print("  板2 均值 %.1f (std %.1f)" % (R[:, 2].mean(), R[:, 2].std()))
        print("  板间差异: %.1f dB" % (R.mean(axis=0).max() - R.mean(axis=0).min()))
    print()

    # ---- T2/T3/T4: 逐板敏感度与分类能力 ----
    print("=" * 72)
    print("T2/T3: 每块板单独对运动量的敏感度 + 单独分类的 LOSO")
    print("=" * 72)

    # 收集: 每板每窗口的 (mean, std, diff) 特征 + 标签
    per_board = {0: [], 1: [], 2: []}
    Y, S = [], []
    board_corr = {0: [], 1: [], 2: []}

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
        lo, hi = csi.min(axis=0), csi.max(axis=0)
        amp = (csi - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)
        step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)

        for bi, bs in enumerate(bouts(a)):
            b0 = int(round(bs * fps))
            b1 = min(int(round((bs + blen(a, bs)) * fps)), len(amp))
            if b1 - b0 < win:
                continue
            i0 = b0
            while i0 + win <= b1:
                seg = amp[i0:i0 + win]
                for bd in range(3):
                    bs_ = seg[:, bd * 80:bd * 80 + 64]
                    per_board[bd].append(np.concatenate([
                        bs_.mean(axis=0), bs_.std(axis=0),
                        np.abs(np.diff(bs_, axis=0)).mean(axis=0)]))
                Y.append(a)
                S.append(int(os.path.basename(p)[0]))
                i0 += stride

    Y = np.array(Y); S = np.array(S)

    # T2: 逐板 1 秒桶的 CSI 能量 vs 运动量 相关性
    for p in files:
        d = np.load(p, allow_pickle=True)
        if "csi" not in d or "kps" not in d:
            continue
        csi = np.asarray(d["csi"], dtype=np.float64)
        kp = d["kps"]
        ts = d["ts"].astype(np.float64)
        T = min(len(csi), len(kp), len(ts))
        csi, kp, ts = csi[:T], kp[:T], ts[:T]
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        ec = {b: [] for b in range(3)}
        ek = []
        for i in range(int(dur)):
            m = (t >= i) & (t < i + 1)
            if m.sum() < 4:
                continue
            for b in range(3):
                seg = csi[m][:, b * 80:b * 80 + 64]
                ec[b].append(np.abs(np.diff(seg, axis=0)).mean())
            step = np.linalg.norm(np.diff(kp[m], axis=0, prepend=kp[m][:1]), axis=2).mean(axis=1)
            ek.append(step.mean())
        if len(ek) < 6:
            continue
        ek = np.array(ek)
        if ek.std() < 1e-12:
            continue
        for b in range(3):
            col = np.array(ec[b])
            if col.std() > 1e-9:
                board_corr[b].append(abs(float(np.corrcoef(col, ek)[0, 1])))

    print("  %-6s %14s %14s" % ("板", "平均|r|", "最大|r|"))
    for b in range(3):
        c = np.array(board_corr[b])
        if len(c):
            print("  板%d   %13.3f %13.3f" % (b, c.mean(), c.max()))
    print()

    def loso(X, tag):
        accs = []
        for ts in sorted(set(S.tolist())):
            tr = np.where(S != ts)[0]
            te = np.where(S == ts)[0]
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            accs.append(float((kn.predict(sc.transform(X[te])) == Y[te]).mean()))
        a = float(np.mean(accs))
        print("  %-30s LOSO %5.1f%%" % (tag, a * 100))
        return a

    print("  单板 vs 组合:")
    feats = {b: np.array(per_board[b]) for b in range(3)}
    for b in range(3):
        loso(feats[b], "只用板%d" % b)
    combo = np.concatenate([feats[b] for b in range(3)], axis=1)
    loso(combo, "三板组合")
    # 板1+板2 (去掉 RSSI 最弱的板0)
    loso(np.concatenate([feats[1], feats[2]], axis=1), "板1+板2 (去掉板0)")
    loso(np.concatenate([feats[0], feats[2]], axis=1), "板0+板2 (去掉板1)")
    print()
    print("  (随机基线 %.1f%%)" % (100 / 13))

    out = {
        "rssi_mean": {str(b): float(np.array(rssi_all)[:, b].mean()) for b in range(3)} if rssi_all else {},
        "board_corr": {str(b): float(np.array(board_corr[b]).mean()) for b in range(3) if len(board_corr[b])},
    }
    with open(r"D:\WiFi-CSI\wiflow-esp32\runs_action\board_contribution.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n  已写入 board_contribution.json")
    return 0


if __name__ == "__main__":
    main()
