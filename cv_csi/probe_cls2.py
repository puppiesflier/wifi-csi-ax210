"""动作分类改进探查: 在已验证的 53.3% 基础上继续挖。

要回答的四个问题:
  1. stride 密度: 探查里用的是 win//4, 密一点会不会更好?
  2. 特征丰富度: 现在是 mean+std+diff(576维), 加更多统计量有没有用?
  3. 类别平衡: 训练集各类窗口数差 4 倍 (bend 7 个 vs stand 84 个), 加权有没有用?
  4. 稳定性: 换随机种子后分数波动多大? 单次结果可信吗?

验收: 每条配置都报 真实/静态/打乱 三者, 只有真实显著高于另两个才算数。
"""
import collections
import itertools
import json
import os
import os.path as osp

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

DATA = r"D:\WiFi-CSI\cv_csi\tata"
MERGE = {"left_lift": "hand_lift", "right_lift": "hand_lift",
         "left_turn": "turn", "right_turn": "turn"}
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "hand_lift": "单手抬起", "turn": "转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    sm = np.convolve(s, np.ones(10) / 10, mode="same")
    t = (ts - ts[0])[:-1]
    lo = float(np.percentile(sm, 10)); hi = float(np.percentile(sm, 95))
    thr = lo + 0.35 * (hi - lo)
    act = sm > thr
    regs, st = [], None
    for i, a in enumerate(act):
        if a and st is None:
            st = i
        elif not a and st is not None:
            if t[i] - t[st] >= min_len:
                regs.append((t[st], t[i]))
            st = None
    if st is not None:
        regs.append((t[st], t[-1]))
    out = []
    for a, b in regs:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def load():
    recs = []
    for act in sorted(os.listdir(DATA)):
        d = osp.join(DATA, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], np.float64)
            ts = np.asarray(z["ts"], np.float64)
            kps = np.asarray(z["kps"], np.float64)
            vis = np.asarray(z["vis"], np.float64)
            n = min(len(csi), len(ts), len(kps))
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            dur = float(ts[-1] - ts[0])
            if dur <= 0:
                continue
            log = np.log1p(np.maximum(csi, 0))
            recs.append(dict(action=act, subject=int(fn[0]), file=fn, log=log, ts=ts,
                             fps=(n - 1) / dur, bouts=motion_bouts(kps, vis, ts),
                             baseline=np.median(log, axis=0)))
    return recs


def rich_feats(seg, mode):
    """seg: (T,192) log1p 幅值"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "both":
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0)])
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(0)
    if mode == "rich":
        d1 = np.diff(sn, axis=0)
        d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
        return np.concatenate([
            sn.mean(0), sn.std(0),
            np.abs(d1).mean(0), d1.std(0),
            np.abs(d2).mean(0),
            np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
        ])
    if mode == "spectral":
        # 频域: 每个子载波的时间序列的功率谱峰值位置 (动作节奏)
        T = len(sn)
        nfft = min(16, T)
        F = np.abs(np.fft.rfft(sn - sn.mean(0), n=nfft, axis=0)) ** 2
        spec = F[1:].mean(axis=0)          # (192,)
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0), spec])
    return np.concatenate([sn.mean(0), sn.std(0)])


def build(recs, win_s, mode, stride_div, bout_align, merge, variant="real", seed=0):
    rng = np.random.default_rng(seed)
    X, Y, S = [], [], []
    for r in recs:
        n = len(r['log'])
        w = max(4, int(round(win_s * r['fps'])))
        st = max(1, w // stride_div)
        for i0 in range(0, n - w + 1, st):
            e = i0 + w - 1
            if bout_align and r['bouts']:
                t1 = float(r['ts'][e] - r['ts'][0])
                if not any(a - .15 <= t1 <= b + .15 for a, b in r['bouts']):
                    continue
            if variant == "static":
                seg = np.tile(r['baseline'], (w, 1))
            elif variant == "shuffle":
                seg = r['log'][i0:i0 + w][rng.permutation(w)]
            else:
                seg = r['log'][i0:i0 + w]
            X.append(rich_feats(seg, mode))
            Y.append(MERGE.get(r['action'], r['action']) if merge else r['action'])
            S.append(r['subject'])
    return np.asarray(X), np.asarray(Y), np.asarray(S)


def loso(X, Y, S, balanced=False, seeds=(42,)):
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    accs, bases = [], []
    for s in sorted(set(S.tolist())):
        tr, te = S != s, S == s
        if len(set(Y[te])) < 2:
            continue
        maj = collections.Counter(Y[tr]).most_common(1)[0][0]
        bases.append(float((Y[te] == maj).mean()))
        for sd in seeds:
            if balanced:
                cnt = collections.Counter(Y[tr])
                w = {c: len(Y[tr]) / (len(cnt) * n) for c, n in cnt.items()}
                clf = RandomForestClassifier(n_estimators=600, random_state=sd,
                                            n_jobs=-1, class_weight=w)
            else:
                clf = RandomForestClassifier(n_estimators=600, random_state=sd, n_jobs=-1)
            clf.fit(Xs[tr], Y[tr])
            accs.append(clf.score(Xs[te], Y[te]))
    return float(np.mean(accs)), float(np.mean(bases))


def main():
    recs = load()
    print("记录 %d\n" % len(recs))

    print("=== 1) 窗口 x stride 密度 x 特征 (10类合并) ===")
    print("%-22s %6s %8s %8s %8s %8s %s"
          % ("配置", "n_win", "动作", "基线", "静态", "打乱", "判定"))
    print("-" * 84)
    best = []
    for win_s, stride_div, mode in itertools.product(
            [2.0, 3.0], [4, 8], ["both", "diff", "rich", "spectral"]):
        X, Y, S = build(recs, win_s, mode, stride_div, True, True)
        if len(X) < 60:
            continue
        acc, base = loso(X, Y, S)
        Xs_, Ys_, Ss_ = build(recs, win_s, mode, stride_div, True, True, "static")
        sa, _ = loso(Xs_, Ys_, Ss_)
        Xh, Yh, Sh = build(recs, win_s, mode, stride_div, True, True, "shuffle")
        ha, _ = loso(Xh, Yh, Sh)
        ok = acc > base * 1.3 and acc > sa * 1.3 and acc > ha * 1.15
        tag = "win=%.1f stride/w%d %s" % (win_s, stride_div, mode)
        print("%-22s %6d %7.1f%% %7.1f%% %7.1f%% %7.1f%% %s"
              % (tag, len(X), acc * 100, base * 100, sa * 100, ha * 100,
                 "PASS" if ok else "-"))
        best.append(dict(tag=tag, win=win_s, div=stride_div, mode=mode, n=len(X),
                          acc=acc, base=base, static=sa, shuffle=ha, ok=ok))
    best.sort(key=lambda x: -x["acc"])
    print("\nTop5:")
    for r in best[:5]:
        print("  %-24s 动作%.1f%% 基线%.1f%% 静态%.1f%% 打乱%.1f%%"
              % (r['tag'], r['acc'] * 100, r['base'] * 100, r['static'] * 100, r['shuffle'] * 100))

    # 2) 类别平衡 + 多种子稳定性, 用最优配置
    top = best[0]
    print("\n=== 2) 类别平衡 + 随机种子稳定性 (配置: %s) ===" % top['tag'])
    X, Y, S = build(recs, top['win'], top['mode'], top['div'], True, True)
    for balanced in (False, True):
        accs = []
        for sd in (42, 7, 13, 99, 2024):
            a, _ = loso(X, Y, S, balanced=balanced, seeds=(sd,))
            accs.append(a)
        print("  class_weight=%-5s 5个种子: %s | 均值 %.1f%% 标准差 %.1f%%"
              % ("balanced" if balanced else "none",
                 " ".join("%.1f%%" % (a * 100) for a in accs),
                 np.mean(accs) * 100, np.std(accs) * 100))

    print("\n=== 3) 训练集各类窗口数 (看不平衡程度) ===")
    for a, c in collections.Counter(Y).most_common():
        print("    %-12s %d" % (CN.get(a, a), c))


if __name__ == "__main__":
    main()
