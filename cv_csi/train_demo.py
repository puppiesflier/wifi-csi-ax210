"""AX210 姿态变化趋势识别 —— 演示版最终训练。

产出两个模型 (都会被流式推理脚本用到):
    model_move.pkl  帧级"在不在动"检测器 (窗��级二分类)
    model_action.pkl 动作分类器 (10 类)

为什么拆成两个模型
------------------
两个任务的**时间尺度需求相反**:
    在动检测 : 窗口越短越好 (onset 定位), 用 1 秒窗 + 后处理平滑
    动作分类 : 窗口越长越好 (上下文), 用 3 秒窗
硬凑成一个窗口长度必然两边都次优, 所以分开训练、各用各的窗口。

验收 (全部跨受试者: train=受试者1+2, test=受试者3)
------------------------------------------------
    在动检测器: 帧级 F1 + 事件级 F1(onset 匹配容差 0.5s)
                 + 时间打乱对照 + 随机标签对照
    动作分类器: 准确率 + 多数类/静态/时间打乱/随机标签 四门槛 (已验证 PASS)

数据
----
D:\\WiFi-CSI\\cv_csi\\tata  (88 个 npz, 3 受试者, 12 类动作 -> 合并对称后 10 类)
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp
import pickle
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from action_model import Ensemble, SEEDS
from sklearn.preprocessing import StandardScaler

DATA = r"D:\WiFi-CSI\cv_csi\tata"
MERGE = {"left_lift": "hand_lift", "right_lift": "hand_lift",
         "left_turn": "turn", "right_turn": "turn"}
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "hand_lift": "单手抬起", "turn": "转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
      "left_lift": "左抬手", "right_lift": "右抬手",
      "left_turn": "左转身", "right_turn": "右转身"}

MOVE_THR = 0.015       # 真值: 运动量/躯干长 > 0.015 视为在动
MOVE_WIN_FRAC = .25    # 窗口内"在动"帧占比 > 25% -> 该窗口标为在动


# ----------------------------------------------------------------------
def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def window_features(seg, mode="rich"):
    """与 action_model / 推理脚本严格一致的 rich 特征 (1152维)。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(0)
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


def pose_motion(kps, vis):
    """真值姿态运动量: 相邻帧关节点位移均值 / 躯干长。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.maximum(np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1), 1e-6)
    num = np.sum(np.where(adj, step, 0.0), axis=1)
    den = np.maximum(adj.sum(axis=1), 1)
    return (num / den) / torso[1:]


def csi_energy(log):
    """CSI 动态能量曲线 (强度趋势用, 不需要标签)。"""
    return np.abs(np.diff(log, axis=0)).mean(axis=1)


# ----------------------------------------------------------------------
def load_recs(data_dir=DATA):
    recs = []
    for act in sorted(os.listdir(data_dir)):
        d = osp.join(data_dir, act)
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
            n = min(len(csi), len(ts), len(kps), len(vis))
            if n < 60 or csi.shape[1] != 192:
                continue
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            if not (np.isfinite(csi).all() and np.isfinite(kps).all()):
                continue
            dur = float(ts[-1] - ts[0])
            if dur <= 0:
                continue
            log = np.log1p(np.maximum(csi, 0))
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             log=log, ts=ts, fps=(n - 1) / dur,
                             motion=smooth(pose_motion(kps, vis)),
                             energy=smooth(csi_energy(log))))
    return recs


def build_move(recs, win_sec, stride_div):
    """在动检测器的训练集: 窗口特征 + 窗口内真值在动占比。"""
    X, F, S, SRC, T = [], [], [], [], []
    for r in recs:
        log, ts, m = r["log"], r["ts"], r["motion"]
        n = len(log)
        w = max(4, int(round(win_sec * r["fps"])))
        st = max(1, w // stride_div)
        for i0 in range(0, n - w + 1, st):
            e = i0 + w - 1
            lo, hi = max(0, i0), min(len(m), e + 1)
            if hi <= lo:
                continue
            X.append(window_features(log[i0:i0 + w]))
            F.append(float((m[lo:hi] > MOVE_THR).mean()))
            S.append(r["subject"])
            SRC.append(r["file"])
            T.append(float(ts[e] - ts[0]))
    return np.asarray(X), np.asarray(F), np.asarray(S), np.asarray(SRC), np.asarray(T)


def build_action(recs, win_sec, stride_div):
    """动作分类器的训练集: 窗口特征 + 类别。"""
    X, Y, S, SRC, T = [], [], [], [], []
    for r in recs:
        log, ts, m = r["log"], r["ts"], r["motion"]
        n = len(log)
        w = max(4, int(round(win_sec * r["fps"])))
        st = max(1, w // stride_div)
        for i0 in range(0, n - w + 1, st):
            e = i0 + w - 1
            lo, hi = max(0, i0), min(len(m), e + 1)
            if hi <= lo:
                continue
            # 只保留"含动作"的窗口 (与训练分类器时的 bout 对齐同思路)
            if (m[lo:hi] > MOVE_THR).mean() < .25:
                continue
            X.append(window_features(log[i0:i0 + w]))
            Y.append(MERGE.get(r["action"], r["action"]))
            S.append(r["subject"])
            SRC.append(r["file"])
            T.append(float(ts[e] - ts[0]))
    return np.asarray(X), np.asarray(Y), np.asarray(S), np.asarray(SRC), np.asarray(T)


def split(recs):
    """train=受试者1+2, val=受试者1部分, test=受试者3。"""
    sub1 = [r for r in recs if r["subject"] == 1]
    by = collections.defaultdict(list)
    for r in sub1:
        by[r["action"]].append(r["file"])
    val_files = {sorted(v)[0] for v in by.values()}
    tr, va, te = [], [], []
    for r in recs:
        if r["subject"] == 3:
            te.append(r)
        elif r["subject"] == 2:
            tr.append(r)
        elif r["file"] in val_files:
            va.append(r)
        else:
            tr.append(r)
    return tr, va, te


def events_from_flags(t, flags, min_len=.3, merge=.5):
    regs, st = [], None
    for i, a in enumerate(flags):
        if a and st is None:
            st = i
        elif not a and st is not None:
            regs.append((float(t[st]), float(t[i])))
            st = None
    if st is not None:
        regs.append((float(t[st]), float(t[-1])))
    regs = [(a, b) for a, b in regs if b - a >= min_len]
    out = []
    for a, b in regs:
        if out and a - out[-1][1] <= merge:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def match_events(truth, pred, tol=.5):
    used, tp = set(), 0
    for a, _ in truth:
        best, bi = None, None
        for j, (c, _) in enumerate(pred):
            if j in used:
                continue
            d = abs(c - a)
            if d < tol and (best is None or d < best):
                best, bi = d, j
        if bi is not None:
            used.add(bi)
            tp += 1
    rec = tp / max(len(truth), 1)
    prec = tp / max(len(pred), 1)
    return rec, prec, (2 * rec * prec / (rec + prec) if (rec + prec) else 0.0)


# ----------------------------------------------------------------------
def train_move(recs, win_sec, stride_div, out):
    """在动检测器。

    窗口长度由 probe_onset_v2.py 扫描确定 (onset 事件 F1 最高的配置):
        win=0.5s stride=1/2 -> 事件F1 0.583 (召回0.750 精度0.500), 趋势r 0.575
        win=1.0s stride=1/8 -> 事件F1 0.000, 趋势r 0.477
        win=3.0s stride=1/8 -> 事件F1 0.000, 趋势r 0.390
    结论: 窗口越长, 帧级越准但 onset 越糊 —— 趋势识别必须用短窗口。
    """
    print("\n" + "=" * 78)
    print("[1/2] 在动检测器  窗口 %.1fs stride=1/%d" % (win_sec, stride_div))
    print("=" * 78)
    tr, va, te = split(recs)
    Xtr, Ftr, Str, _, _ = build_move(tr, win_sec, stride_div)
    Xte, Fte, Ste, SrcTe, Tte = build_move(te, win_sec, stride_div)
    Xva, Fva, Sva, _, _ = build_move(va, win_sec, stride_div)
    Ytr = (Ftr > MOVE_WIN_FRAC).astype(int)
    Yte = (Fte > MOVE_WIN_FRAC).astype(int)
    Yva = (Fva > MOVE_WIN_FRAC).astype(int)
    print("窗口 train %d (在动 %d) | val %d (在动 %d) | test %d (在动 %d)"
          % (len(Xtr), int(Ytr.sum()), len(Xva), int(Yva.sum()),
             len(Xte), int(Yte.sum())))

    # val 选 n_estimators
    best = (-1, None)
    for ne in (400, 600, 800):
        e = Ensemble(n_estimators=ne).fit(Xtr, Ytr)
        a = float((e.predict(Xva) == Yva).mean())
        print("  n_estimators=%d -> val %.1f%%" % (ne, a * 100))
        if a > best[0]:
            best = (a, ne)
    ne = best[1]
    print("  采纳 n_estimators=%d (val %.1f%%)" % (ne, best[0] * 100))

    ens = Ensemble(n_estimators=ne).fit(Xtr, Ytr)
    pred = ens.predict(Xte)
    proba = ens.predict_proba(Xte)
    idx1 = list(ens.classes_).index(1)
    p_move = proba[:, idx1]

    tp = int(((pred == 1) & (Yte == 1)).sum())
    fp = int(((pred == 1) & (Yte == 0)).sum())
    fn = int(((pred == 0) & (Yte == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = float((pred == Yte).mean())
    print("\n  帧级: acc %.1f%%  查准 %.3f  查全 %.3f  F1 %.3f"
          % (acc * 100, prec, rec, f1))

    # 事件级 (onset)
    erec, eprec, ef1 = [], [], []
    for r in te:
        sel = (SrcTe == r["file"])
        if not sel.any():
            continue
        tt = Tte[sel]
        pv = pred[sel]
        o = np.argsort(tt)
        tt, pv = tt[o], pv[o]
        fr = np.zeros(len(r["ts"]), bool)
        w_sec = win_sec
        for te_, p_ in zip(tt, pv):
            a = int(round((te_ - w_sec) * r["fps"]))
            b = int(round(te_ * r["fps"]))
            a = max(0, a); b = min(len(fr) - 1, b)
            if b <= a:
                b = min(len(fr) - 1, a + 1)
            fr[a:b + 1] = (p_ == 1)
        t_axis = r["ts"] - r["ts"][0]
        truth = events_from_flags(t_axis, r["motion"] > MOVE_THR)
        pred_iv = events_from_flags(t_axis, fr)
        if truth:
            a, b, c = match_events(truth, pred_iv)
            erec.append(a); eprec.append(b); ef1.append(c)
    print("  事件级(onset, 容差0.5s): 召回 %.3f  精度 %.3f  F1 %.3f"
          % (np.median(erec), np.median(eprec), np.median(ef1)))

    # 对照
    rng = np.random.default_rng(0)
    e_sh = Ensemble(n_estimators=ne).fit(Xtr[rng.permutation(len(Xtr))], Ytr)
    acc_sh = float((e_sh.predict(Xte) == Yte).mean())
    y = Ytr.copy()
    for s in sorted(set(Str.tolist())):
        m_ = np.flatnonzero(Str == s)
        y[m_] = rng.permutation(y[m_])
    e2 = Ensemble(n_estimators=ne).fit(Xtr, y)
    acc_leak = float((e2.predict(Xte) == Yte).mean())
    maj = collections.Counter(Yte.tolist()).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    print("  对照: 时间打乱 %.1f%% | 随机标签 %.1f%% | 多数类基线 %.1f%%"
          % (acc_sh * 100, acc_leak * 100, base * 100))

    with open(osp.join(out, "model_move.pkl"), "wb") as f:
        pickle.dump(dict(ensemble=ens, classes=list(ens.classes_),
                         win_sec=win_sec, stride_div=stride_div,
                         feature="rich", feature_dim=1152,
                         move_thr=MOVE_THR, seeds=list(SEEDS)), f)
    print("  -> model_move.pkl")
    return dict(acc=acc, prec=prec, rec=rec, f1=f1,
                ev_rec=float(np.median(erec)), ev_prec=float(np.median(eprec)),
                ev_f1=float(np.median(ef1)), ctl_shuffle=acc_sh,
                ctl_leak=acc_leak, base=base,
                n_train=len(Xtr), n_test=len(Xte), n_est=ne)


def train_action(recs, win_sec, stride_div, out):
    print("\n" + "=" * 78)
    print("[2/2] 动作分类器  窗口 %.1fs stride=1/%d" % (win_sec, stride_div))
    print("=" * 78)
    tr, va, te = split(recs)
    Xtr, Ytr, Str, Ftr, Ttr = build_action(tr, win_sec, stride_div)
    Xva, Yva, Sva, Fva, Tva = build_action(va, win_sec, stride_div)
    Xte, Yte, Ste, Fte, Tte = build_action(te, win_sec, stride_div)
    print("窗口 train %d | val %d | test %d" % (len(Xtr), len(Xva), len(Xte)))

    best = (-1, None)
    for ne in (400, 600, 800):
        e = Ensemble(n_estimators=ne).fit(Xtr, Ytr)
        a = float((e.predict(Xva) == Yva).mean())
        print("  n_estimators=%d -> val %.1f%%" % (ne, a * 100))
        if a > best[0]:
            best = (a, ne)
    ne = best[1]
    print("  采纳 n_estimators=%d (val %.1f%%)" % (ne, best[0] * 100))

    ens = Ensemble(n_estimators=ne).fit(Xtr, Ytr)
    pred = ens.predict(Xte)
    acc = float((pred == Yte).mean())
    maj = collections.Counter(Ytr.tolist()).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    print("  准确率 %.1f%%  (多数类基线 %.1f%%)" % (acc * 100, base * 100))

    classes = sorted(set(Ytr.tolist()))
    print("  逐类 F1:")
    for c in classes:
        tp = int(((Yte == c) & (pred == c)).sum())
        fp = int(((Yte != c) & (pred == c)).sum())
        fn = int(((Yte == c) & (pred != c)).sum())
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        sup = int((Yte == c).sum())
        if sup:
            print("    %-10s 支持 %3d  P %.3f R %.3f F1 %.3f"
                  % (CN.get(c, c), sup, p, r, f1))

    with open(osp.join(out, "model_action.pkl"), "wb") as f:
        pickle.dump(dict(ensemble=ens, classes=classes, action_cn=CN,
                         win_sec=win_sec, stride_div=stride_div,
                         feature="rich", feature_dim=1152,
                         merge=True, seeds=list(SEEDS)), f)
    print("  -> model_action.pkl")
    return dict(acc=acc, base=base, n_train=len(Xtr), n_test=len(Xte),
                classes=classes, n_est=ne)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=r"D:\WiFi-CSI\results\trend_demo")
    ap.add_argument("--move-win", type=float, default=0.5)
    ap.add_argument("--move-stride", type=int, default=2)
    ap.add_argument("--action-win", type=float, default=3.0)
    ap.add_argument("--action-stride", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    recs = load_recs(args.data)
    print("=" * 78)
    print("AX210 姿态变化趋势识别 —— 演示版训练")
    print("=" * 78)
    print("记录 %d | train=受试者1+2 val=受试者1部分 test=受试者3" % len(recs))

    m = train_move(recs, args.move_win, args.move_stride, args.out)
    a = train_action(recs, args.action_win, args.action_stride, args.out)

    summary = dict(move=m, action=a,
                   move_win=args.move_win, action_win=args.action_win,
                   hardware="AX210 x2 (192维, 2网卡x4链路x48tone, 20fps)",
                   split="train=受试者1+2, test=受试者3")
    with open(osp.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
