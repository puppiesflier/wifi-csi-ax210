"""探针: 这批 AX210 CSI 里到底有没有可提取的动作信号?

验收框架 (三条线同时看, 任一条不达标就说明没学到动作)
    A. 动作识别 (LOSO, 严格跨受试者)  > 多数类基线
    B. 静态基线对照 (把窗口换成该段静态基线) 的动作识别  -- 若 A 不显著高于 B,
       说明模型读的是静态多径, 不是动作动态
    C. 受试者识别 (LOSO)  ~ 随机 33%  -- 若很高, 说明在利用位置/身份捷径

扫参维度: 窗口帧数 x 归一化方式 x 是否 bout 对齐
"""
import argparse
import collections
import os
import os.path as osp

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DATA = r"D:\WiFi-CSI\cv_csi\tata"
SINGLE_ACT = ("front_walk", "left_and_right_walk", "lie")


# ----------------------------------------------------------------------
def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    """姿态运动量定位动作区间。"""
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
    merged = []
    for a, b in regs:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def load_records():
    recs = []
    for act in sorted(os.listdir(DATA)):
        d = osp.join(DATA, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], dtype=np.float64)
            ts = np.asarray(z["ts"], dtype=np.float64)
            kps = np.asarray(z["kps"], dtype=np.float64)
            vis = np.asarray(z["vis"], dtype=np.float64)
            n = min(len(csi), len(ts), len(kps), len(vis))
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            t = ts - ts[0]
            dur = float(t[-1])
            if dur <= 0:
                continue
            fps = (n - 1) / dur
            bouts = motion_bouts(kps, vis, ts)
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             log=np.log1p(np.maximum(csi, 0)), ts=ts, kps=kps, vis=vis,
                             fps=fps, bouts=bouts,
                             baseline=np.median(np.log1p(np.maximum(csi, 0)), axis=0)))
    return recs


def window_feats(rec, win, stride, norm, use_static):
    """产出 (features, label) 列表。"""
    log = rec["baseline"] if use_static else rec["log"]
    n = len(rec["log"])
    fps = rec["fps"]
    w = max(4, int(round(win * fps)))
    st = max(1, int(round(stride * fps)))
    feats, tmid = [], []
    for i0 in range(0, n - w + 1, st):
        if use_static:
            # 静态基线: 整段常数, 窗口内没有动态 -> 特征只反映"这段是谁/在哪"
            seg = np.tile(rec["baseline"], (w, 1))
        else:
            seg = log[i0:i0 + w]
        if norm == "raw":
            f = np.concatenate([seg.mean(0), seg.std(0)])
        elif norm == "winsor":
            mu = seg.mean(axis=0, keepdims=True)
            sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
            sn = (seg - mu) / sd
            f = np.concatenate([sn.mean(0), sn.std(0),
                                np.abs(np.diff(sn, axis=0)).mean(0)])
        elif norm == "diff":
            f = np.concatenate([np.abs(np.diff(seg, axis=0)).mean(0), seg.std(0)])
        else:
            raise ValueError(norm)
        feats.append(f)
        tmid.append(float(rec["ts"][i0 + w - 1] - rec["ts"][0]))
    return np.asarray(feats), np.asarray(tmid)


def build(recs, win, stride, norm, bout_align, use_static):
    X, Y, S = [], [], []
    for r in recs:
        f, tm = window_feats(r, win, stride, norm, use_static)
        for i in range(len(f)):
            if bout_align and r["bouts"]:
                inside = any(a - .15 <= tm[i] <= b + .15 for a, b in r["bouts"])
                if not inside:
                    continue
            X.append(f[i]); Y.append(r["action"]); S.append(r["subject"])
    return np.asarray(X), np.asarray(Y), np.asarray(S)


def evaluate(X, Y, S, clf_name="rf"):
    """LOSO: 动作识别 / 受试者识别 / 多数类基线"""
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    act_acc, subj_acc, base_acc = [], [], []
    for s in sorted(set(S.tolist())):
        tr, te = S != s, S == s
        if len(set(Y[te])) < 2:
            continue
        if clf_name == "rf":
            m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        else:
            m = LogisticRegression(max_iter=3000)
        m.fit(Xs[tr], Y[tr])
        act_acc.append(m.score(Xs[te], Y[te]))
        maj = collections.Counter(Y[tr]).most_common(1)[0][0]
        base_acc.append(float((Y[te] == maj).mean()))
        m2 = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        m2.fit(Xs[tr], S[tr])
        subj_acc.append(m2.score(Xs[te], S[te]))
    return float(np.mean(act_acc)), float(np.mean(base_acc)), float(np.mean(subj_acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    recs = load_records()
    print("记录 %d 个 (%.1f fps)" % (len(recs), np.mean([r["fps"] for r in recs])))
    print("每段的 bout 数: 平均 %.1f, 覆盖动作时长占比 %.1f%%"
          % (np.mean([len(r["bouts"]) for r in recs]),
             100 * np.mean([sum(b - a for a, b in r["bouts"]) /
                            max(float(r["ts"][-1] - r["ts"][0]), 1e-9) for r in recs])))
    print()
    print("=" * 92)
    print("探针: 动作识别(LOSO) vs 多数类基线 | 静态基线对照 | 受试者识别")
    print("=" * 92)
    print("%-6s %-9s %-6s %6s %8s %8s %8s %8s"
          % ("win_s", "norm", "bout", "n_win", "动作", "基线", "静态对照", "受试者"))

    wins = [0.25, 0.5, 1.0, 2.0] if not args.quick else [0.5, 1.0]
    norms = ["raw", "winsor", "diff"]
    for win in wins:
        for norm in norms:
            for bout in (False, True):
                X, Y, S = build(recs, win, 0.2, norm, bout, False)
                if len(X) < 100:
                    continue
                a, b, s = evaluate(X, Y, S)
                Xs, Ys, Ss = build(recs, win, 0.2, norm, bout, True)
                sa, _, _ = evaluate(Xs, Ys, Ss)
                flag = ""
                if a > b * 1.15 and a > sa * 1.15:
                    flag = "  <== 达标"
                print("%-6.2f %-9s %-6s %6d %7.1f%% %7.1f%% %7.1f%% %7.1f%%%s"
                      % (win, norm, "对齐" if bout else "整段", len(X),
                         a * 100, b * 100, sa * 100, s * 100, flag))


if __name__ == "__main__":
    main()
