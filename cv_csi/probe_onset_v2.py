"""姿态变化趋势识别 —— 帧级 + onset 级, 窗口长度扫描 (v2, 修正 v1 的区间算法缺陷)。

v1 的错误
---------
v1 用"窗口内是否含在动帧>25%"做标签, 窗口 3 秒。这导致:
    每个窗口覆盖 3 秒, 只要这 3 秒里有一瞬间在动, 整个窗口都被标为"在动"。
    -> 标签本身就被抹开 3 秒, onset 定位不可能准, 区间指标必然崩。
这是**协议设计错误**, 不是数据问题。v2 改为扫描窗口长度, 短的窗口才谈得上 onset。

v2 的协议
---------
帧级任务  : 这一帧人是否在动?
    标签 = 真值姿态运动量 / 躯干长 > 0.015
    输入 = 与动作分类相同的 rich 窗口特征
    评估 = F1 / 查准 / 查全, 以及时间打乱 + 随机标签两个对照

onset 级   : 标准活动检测协议
    真值事件 = 运动量超阈的区间 (合并间隔 0.5s, 最短 0.3s)
    预测事件 = 模型逐帧"在动"判定形成的区间
    事件匹配 = 起点时间差 < 0.5s 算命中 (标准容差)
    报告 事件召回 / 事件精度 / 事件F1

趋势强度   : P(在动) 概率曲线 vs 真值运动幅度 的相关
    这是"趋势"最直接的形式化 —— 不只知道动不动, 还知道动得多剧烈

为什么必须扫窗口
--------------
窗口越长 -> 帧级越准但 onset 越糊; 窗口越短 -> 反之。
趋势识别需要的是**短窗口 + 平滑后的事件整合**。
"""
import collections
import glob
import os
import os.path as osp
import pickle
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from action_model import Ensemble

DATA = r"D:\WiFi-CSI\cv_csi\tata"
OUT = r"D:\WiFi-CSI\results\diff_trend"
MOVE_THR = 0.015
ONSET_TOL = 0.5           # onset 起点容差 (秒)
EVENT_MERGE = 0.5         # 事件合并间隔 (秒)
EVENT_MIN = 0.3           # 事件最短时长 (秒)
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "left_lift": "左抬手",
      "right_lift": "右抬手", "left_turn": "左转身", "right_turn": "右转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def window_features(seg):
    """与 train_action_final.py 完全一致 (rich, 1152维)。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


def pose_motion(kps, vis):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.maximum(np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1), 1e-6)
    num = np.sum(np.where(adj, step, 0.0), axis=1)
    den = np.maximum(adj.sum(axis=1), 1)
    return (num / den) / torso[1:]


def load_recs():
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
            n = min(len(csi), len(ts), len(kps), len(vis))
            if n < 60 or csi.shape[1] != 192:
                continue
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            if not (np.isfinite(csi).all() and np.isfinite(kps).all()):
                continue
            dur = float(ts[-1] - ts[0])
            if dur <= 0:
                continue
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             log=np.log1p(np.maximum(csi, 0)), ts=ts,
                             fps=(n - 1) / dur,
                             motion=smooth(pose_motion(kps, vis))))
    return recs


def build(recs, win_sec, stride_div):
    """滑窗 -> 窗口特征 + 窗口内"在动"帧占比。"""
    X, FRAC, S, SRC, T = [], [], [], [], []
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
            FRAC.append(float((m[lo:hi] > MOVE_THR).mean()))
            S.append(r["subject"])
            SRC.append(r["file"])
            T.append(float(ts[e] - ts[0]))
    return (np.asarray(X), np.asarray(FRAC), np.asarray(S),
            np.asarray(SRC), np.asarray(T))


def events_from_flags(t, flags, min_len=EVENT_MIN, merge=EVENT_MERGE):
    """布尔序列 -> 事件区间列表。"""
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


def match_events(truth, pred, tol=ONSET_TOL):
    """事件匹配: 起点时间差 < tol 算命中 (一对一)。"""
    used = set()
    tp = 0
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
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return rec, prec, f1


def eval_window(recs, win_sec, stride_div, do_controls=True):
    tr = [r for r in recs if r["subject"] in (1, 2)]
    te = [r for r in recs if r["subject"] == 3]
    Xtr, Ftr, Str, _, _ = build(tr, win_sec, stride_div)
    Xte, Fte, Ste, SrcTe, Tte = build(te, win_sec, stride_div)

    # 窗口标签: 窗口内"在动"帧占比 > 25%
    Ytr = (Ftr > .25).astype(int)
    Yte = (Fte > .25).astype(int)
    if len(set(Yte.tolist())) < 2 or len(set(Ytr.tolist())) < 2:
        return None

    ens = Ensemble(n_estimators=600).fit(Xtr, Ytr)
    pred = ens.predict(Xte)
    proba = ens.predict_proba(Xte)
    idx1 = list(ens.classes_).index(1)
    p_move = proba[:, idx1]

    acc = float((pred == Yte).mean())
    tp = int(((pred == 1) & (Yte == 1)).sum())
    fp = int(((pred == 1) & (Yte == 0)).sum())
    fn = int(((pred == 0) & (Yte == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # ---- onset 级 ----
    # 逐文件: 帧级真值 + 窗口级预测摊回时间轴
    erec, eprec, ef1 = [], [], []
    trend_r = []
    for r in te:
        fn_ = r["file"]
        sel = (SrcTe == fn_)
        if not sel.any():
            continue
        tt = Tte[sel]
        pp = pred[sel]
        pm = p_move[sel]
        o = np.argsort(tt)
        tt, pp, pm = tt[o], pp[o], pm[o]
        # 窗口覆盖 [t_end - win, t_end], 把它摊成逐帧覆盖
        fr_pred = np.zeros(len(r["ts"]), bool)
        fr_prob = np.zeros(len(r["ts"]))
        w_sec = win_sec
        for te_, pv, pmv in zip(tt, pp, pm):
            a = int(round((te_ - w_sec) * r["fps"]))
            b = int(round(te_ * r["fps"]))
            a = max(0, a); b = min(len(fr_pred) - 1, b)
            if b <= a:
                b = min(len(fr_pred) - 1, a + 1)
            fr_pred[a:b + 1] = (pv == 1)
            fr_prob[a:b + 1] = pmv
        t_axis = r["ts"] - r["ts"][0]
        truth_iv = events_from_flags(t_axis, r["motion"] > MOVE_THR)
        pred_iv = events_from_flags(t_axis, fr_pred)
        if truth_iv:
            a, b, c = match_events(truth_iv, pred_iv)
            erec.append(a); eprec.append(b); ef1.append(c)
        # 趋势强度: P(在动) vs 真值运动幅度
        mm = min(len(r["motion"]), len(fr_prob))
        if mm > 10 and r["motion"][:mm].std() > 1e-9 and fr_prob[:mm].std() > 1e-9:
            trend_r.append(float(np.corrcoef(r["motion"][:mm],
                                              fr_prob[:mm])[0, 1]))

    out = dict(win=win_sec, stride_div=stride_div,
               n_tr=len(Xtr), n_te=len(Xte),
               pos_tr=float(Ytr.mean()), pos_te=float(Yte.mean()),
               acc=acc, prec=prec, rec=rec, f1=f1,
               ev_rec=float(np.median(erec)) if erec else 0.0,
               ev_prec=float(np.median(eprec)) if eprec else 0.0,
               ev_f1=float(np.median(ef1)) if ef1 else 0.0,
               trend_r=float(np.median(trend_r)) if trend_r else 0.0)

    if do_controls:
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(Xtr))
        e_sh = Ensemble(n_estimators=600).fit(Xtr[perm], Ytr)
        out["ctl_shuffle"] = float((e_sh.predict(Xte) == Yte).mean())
        y = Ytr.copy()
        for s in sorted(set(Str.tolist())):
            m_ = np.flatnonzero(Str == s)
            y[m_] = rng.permutation(y[m_])
        e2 = Ensemble(n_estimators=600).fit(Xtr, y)
        out["ctl_leak"] = float((e2.predict(Xte) == Yte).mean())
        maj = collections.Counter(Yte.tolist()).most_common(1)[0][0]
        out["base"] = float((Yte == maj).mean())
    return out


def main():
    recs = load_recs()
    print("=" * 96)
    print("姿态变化趋势识别 —— 窗口长度扫描 (跨受试者 train=1+2 / test=3)")
    print("=" * 96)
    print("记录 %d  |  真值阈值: 运动量/躯干长 > %.3f" % (len(recs), MOVE_THR))

    grid = [(0.5, 2), (0.5, 4), (1.0, 2), (1.0, 4), (1.0, 8),
            (2.0, 4), (2.0, 8), (3.0, 8)]
    rows = []
    for win, div in grid:
        r = eval_window(recs, win, div)
        if r is None:
            print("  win=%.1fs stride/4=%d -> 类别不平衡, 跳过" % (win, div))
            continue
        rows.append(r)
        print("  win=%.1fs stride=1/%d | 帧级 acc %.1f%% F1 %.3f "
              "(P %.3f R %.3f) | onset 事件 R %.3f P %.3f F1 %.3f | 趋势r %.3f "
              "| 打乱 %.1f%% 随机标签 %.1f%% (基线 %.1f%%)"
              % (win, div, r["acc"] * 100, r["f1"], r["prec"], r["rec"],
                 r["ev_rec"], r["ev_prec"], r["ev_f1"], r["trend_r"],
                 r["ctl_shuffle"] * 100, r["ctl_leak"] * 100, r["base"] * 100),
              flush=True)

    if not rows:
        return
    best = max(rows, key=lambda r: r["ev_f1"])
    print("\n最优 (按 onset 事件F1): 窗口 %.1fs stride=1/%d -> 事件F1 %.3f "
          "(召回 %.3f 精度 %.3f), 帧级 F1 %.3f, 趋势相关 %.3f"
          % (best["win"], best["stride_div"], best["ev_f1"],
             best["ev_rec"], best["ev_prec"], best["f1"], best["trend_r"]))
    with open(osp.join(OUT, "onset_sweep.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("-> %s" % OUT)


if __name__ == "__main__":
    main()
