"""趋势识别 v2: 修正反事实基线暴露的问题。

v1 的问题
---------
真实 CSI:  事件 F1 0.523, 边界误差 0.75 s
静态基线:  事件 F1 0.641, 边界误差 16.12 s   <-- 比真实 CSI 还高!

这不是模型好, 而是**评估口径有漏洞**:
  * 静态基线的特征恒定 -> 预测出一个覆盖整条录制的"在动"段
  * 而真值事件也常常覆盖整条录制 (比如一个连续动作从头做到尾)
  * "有重叠就算命中" -> 静态基线用一个巨��段命中了所有真值段

修正
----
1. **严格匹配**: 要求预测段与真值段的**重叠比例** >= 0.5 (IoU>=0.5)
   才算命中, 而不是"有重叠就算"
2. **边界误差只对命中的段统计**, 并且额外报一个"边界误差归一化":
   边界误差 / 段长, 避免长段天然占优
3. **补一个最强的反事实: 时间平移** (把整条录制的 CSI 沿时间轴平移
   若干秒再预测)。若平移后性能不降, 说明模型学的是"大致节奏"而不是
   "精确时间对应" —— 这是老师同学那边没做的检验, 也是最关键的一条
4. **补一个: 标签打乱** (把每条记录的"在动"标签整体平移 5 秒)
5. 报一个**事件级 F1 的同时**, 报**逐窗在动判别**的 AUC (或 F1),
   因为逐窗判别比事件匹配更稳, 不受巨��段影响

另外补充: 动作起止检测的"真值"来自姿态运动量, 这是摄像头的 ground truth,
CSI 侧是待预测量, 两者不同源, 所以这个任务本质是"用 CSI 预测摄像头看到的
动作节奏"。
"""
import collections
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import SRC_20FPS, ACTION_CN, parse_dirname

OUT = r"D:\WiFi-CSI\results\trend_recognition"
WIN_SEC = 2.0
STRIDE_SEC = 0.25


def load_full_record(dirname):
    f = sorted(glob.glob(osp.join(SRC_20FPS, dirname, "*.npz")))
    if not f:
        return None
    z = np.load(f[0], allow_pickle=True)
    meta = json.loads(z["meta"].item())
    if meta.get("pose_source") == "missing":
        return None
    csi = np.asarray(z["csi"], np.float32)
    ts = np.asarray(z["ts"], np.float64)
    kps = np.asarray(z["kps"], np.float32)
    vis = np.asarray(z["vis"], np.float32)
    n = min(len(csi), len(ts), len(kps), len(vis))
    if n < 40 or not np.isfinite(kps).all():
        return None
    subject, action = parse_dirname(dirname)
    return dict(dir=dirname, subject=subject, action=action,
                csi=csi[:n], ts=ts[:n], kps=kps[:n], vis=vis[:n])


def pose_motion(kps, vis):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1)
    return s / np.maximum(torso[:-1], .05)


def motion_truth(kps, vis, ts):
    m = pose_motion(kps, vis)
    if len(m) < 5:
        return None, None
    k = 5
    sm = np.convolve(m, np.ones(k) / k, mode="same")
    lo = float(np.percentile(sm, 20))
    hi = float(np.percentile(sm, 95))
    thr = lo + 0.4 * (hi - lo)
    return (sm > thr), ts[1:]


def window_features(csi, s, e):
    seg = csi[s:e + 1]
    log = np.log1p(np.maximum(seg, 0)).astype(np.float32)
    mu = log.mean(axis=0, keepdims=True)
    sd = np.maximum(log.std(axis=0, keepdims=True), .01)
    sn = (log - mu) / sd
    return np.concatenate([sn.mean(axis=0), sn.std(axis=0),
                           np.abs(np.diff(sn, axis=0)).mean(axis=0)
                           if len(sn) > 1 else np.zeros(log.shape[1])])


def make_windows(rec):
    ts = rec['ts']
    moving, mt = motion_truth(rec['kps'], rec['vis'], ts)
    if moving is None:
        return None
    n = len(ts)
    fps = (n - 1) / float(ts[-1] - ts[0])
    w = max(4, int(round(WIN_SEC * fps)))
    st = max(1, int(round(STRIDE_SEC * fps)))
    X, T, E, M = [], [], [], []
    for s in range(0, n - w + 1, st):
        e = s + w - 1
        if np.diff(ts[s:e + 1]).max() > 0.5:
            continue
        i0 = int(np.searchsorted(mt, ts[s], side="left"))
        i1 = int(np.searchsorted(mt, ts[e], side="right"))
        if i1 <= i0:
            continue
        X.append(window_features(rec['csi'], s, e))
        T.append(float(ts[e] - ts[0]))
        E.append(e)
        M.append(float(moving[i0:i1].mean()))
    if not X:
        return None
    return (np.asarray(X, np.float32), np.asarray(T), np.asarray(E),
            np.asarray(M))


def events_from_bool(moving, t, min_len=0.5, merge_gap=0.8):
    ev = []
    s = None
    for i, v in enumerate(moving):
        if v and s is None:
            s = i
        elif not v and s is not None:
            ev.append((float(t[s]), float(t[i - 1])))
            s = None
    if s is not None:
        ev.append((float(t[s]), float(t[-1])))
    out = []
    for a, b in ev:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if b - a >= min_len]


def match_events_strict(true_ev, pred_ev, iou_thr=0.5):
    """严格匹配: IoU >= 0.5 才算命中 (一对一贪心, 按 IoU 从大到小)。"""
    pairs = []
    for i, (ta, tb) in enumerate(true_ev):
        for j, (pa, pb) in enumerate(pred_ev):
            ov = min(tb, pb) - max(ta, pa)
            if ov <= 0:
                continue
            union = max(tb, pb) - min(ta, pa)
            iou = ov / max(union, 1e-9)
            if iou >= iou_thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    ut, up, hit, bnd, rel = set(), set(), 0, [], []
    for iou, i, j in pairs:
        if i in ut or j in up:
            continue
        ut.add(i); up.add(j); hit += 1
        ta, tb = true_ev[i]; pa, pb = pred_ev[j]
        bnd.append(max(abs(pa - ta), abs(pb - tb)))
        rel.append(max(abs(pa - ta), abs(pb - tb)) / max(tb - ta, 1e-9))
    tp = hit
    prec = tp / len(pred_ev) if pred_ev else 0.0
    rec = tp / len(true_ev) if true_ev else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(recall=rec, precision=prec, f1=f1,
                n_true=len(true_ev), n_pred=len(pred_ev),
                bnd_mean=float(np.mean(bnd)) if bnd else float('nan'),
                bnd_rel=float(np.mean(rel)) if rel else float('nan'))


def window_f1(pred_bin, true_bin):
    tp = int((pred_bin & true_bin).sum())
    fp = int((pred_bin & ~true_bin).sum())
    fn = int((~pred_bin & true_bin).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return f, p, r


def _nanmean(v):
    """忽略 NaN 的均值, 全 NaN 时返回 NaN (不警告)。"""
    a = np.asarray(v, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float('nan')


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for d in sorted(os.listdir(SRC_20FPS)):
        if not osp.isdir(osp.join(SRC_20FPS, d)):
            continue
        r = load_full_record(d)
        if r is not None:
            recs.append(r)
    tr_recs = [r for r in recs if r['subject'] in (1, 2)]
    te_recs = [r for r in recs if r['subject'] == 3]
    print("整条录制 %d 条 | train(受试者1+2) %d | test(受试者3) %d"
          % (len(recs), len(tr_recs), len(te_recs)))

    data = {}
    for r in recs:
        w = make_windows(r)
        if w is not None:
            data[r['dir']] = (r, w)
    tr = [(data[r['dir']][0], data[r['dir']][1]) for r in tr_recs if r['dir'] in data]
    te = [(data[r['dir']][0], data[r['dir']][1]) for r in te_recs if r['dir'] in data]

    Xtr = np.concatenate([w[0] for _r, w in tr])
    Ytr_mov = (np.concatenate([w[3] for _r, w in tr]) > 0.5).astype(int)
    Ytr_act = np.concatenate([[r['action']] * len(w[0]) for r, w in tr])
    sc = StandardScaler().fit(Xtr)
    rf_mov = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                    random_state=42, n_jobs=-1)
    rf_mov.fit(sc.transform(Xtr), Ytr_mov)
    # 动作类型分类器: 只用"在动"的窗训练
    m_tr = Ytr_mov > 0
    rf_act = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                    random_state=42, n_jobs=-1)
    rf_act.fit(sc.transform(Xtr[m_tr]), Ytr_act[m_tr])
    print("特征 %d 维 | 训练窗 %d | 训练集在动比例 %.3f | 动作类 %d"
          % (Xtr.shape[1], len(Xtr), Ytr_mov.mean(), len(set(Ytr_act[m_tr].tolist()))))

    results = {}

    def eval_variant(tag, X_of_rec):
        """X_of_rec(rec) -> 与原窗口数一致的特征矩阵"""
        rows = []
        for r, w in te:
            X, T, E, M = w
            true_bin = M > 0.5
            ev_true = events_from_bool(true_bin, T)
            Xf = X_of_rec(r, w)
            if Xf is None or len(Xf) != len(X):
                continue
            p = rf_mov.predict(sc.transform(Xf))
            pred_bin = p > 0.5
            ev_pred = events_from_bool(pred_bin, T)
            mt = match_events_strict(ev_true, ev_pred)
            f1, p_, r_ = window_f1(pred_bin, true_bin)
            # 动作类型: 只在真值"在动"的窗上评
            if true_bin.any():
                pa = rf_act.predict(sc.transform(Xf[true_bin]))
                acc_act = float((pa == r['action']).mean())
            else:
                acc_act = float('nan')
            rows.append(dict(dir=r['dir'], action=r['action'],
                             ev_recall=mt['recall'], ev_prec=mt['precision'],
                             ev_f1=mt['f1'], bnd=mt['bnd_mean'],
                             bnd_rel=mt['bnd_rel'],
                             win_f1=f1, win_p=p_, win_r=r_,
                             act_acc=acc_act,
                             n_true=mt['n_true'], n_pred=mt['n_pred']))
        out = dict(tag=tag,
                   ev_recall=_nanmean([x['ev_recall'] for x in rows]),
                   ev_prec=_nanmean([x['ev_prec'] for x in rows]),
                   ev_f1=_nanmean([x['ev_f1'] for x in rows]),
                   bnd_err=_nanmean([x['bnd'] for x in rows]),
                   bnd_rel=_nanmean([x['bnd_rel'] for x in rows]),
                   win_f1=_nanmean([x['win_f1'] for x in rows]),
                   win_p=_nanmean([x['win_p'] for x in rows]),
                   win_r=_nanmean([x['win_r'] for x in rows]),
                   act_acc=_nanmean([x['act_acc'] for x in rows]))
        results[tag] = out
        print("\n[%s]" % tag)
        print("  事件级(IoU>=0.5): 召回 %.3f 精确 %.3f F1 %.3f | 边界误差 %.2f s (相对段长 %.2f)"
              % (out['ev_recall'], out['ev_prec'], out['ev_f1'],
                 out['bnd_err'], out['bnd_rel']))
        print("  逐窗在动判别: F1 %.3f (P %.3f R %.3f)" %
              (out['win_f1'], out['win_p'], out['win_r']))
        if 'act_acc' in out:
            print("  在动段内动作分类准确率 %.3f" % out['act_acc'])
        return rows

    print("\n" + "=" * 74)
    print("真实 CSI")
    print("=" * 74)
    rows_real = eval_variant("real", lambda r, w: w[0])

    print("\n" + "=" * 74)
    print("反事实 1: 静态多径 (窗口内容 = 该记录的静态基线)")
    print("=" * 74)

    def f_static(r, w):
        base = np.median(np.log1p(np.maximum(r['csi'], 0)), axis=0)
        mu = base.mean(axis=0, keepdims=True)
        sd = np.maximum(base.std(axis=0, keepdims=True), .01)
        sn = (base - mu) / sd
        f = np.concatenate([sn, np.zeros_like(sn), np.zeros_like(sn)])
        return np.tile(f, (len(w[0]), 1))
    eval_variant("static", f_static)

    print("\n" + "=" * 74)
    print("反事实 2: 时间打乱 (整条记录的帧顺序打乱)")
    print("=" * 74)

    def f_shuffle(r, w):
        rng = np.random.default_rng(abs(hash(r['dir'])) % (2 ** 31))
        idx = rng.permutation(len(r['csi']))
        rs = dict(r); rs['csi'] = r['csi'][idx]
        X, T, E, M = w
        ts = r['ts']; n = len(ts)
        fps = (n - 1) / float(ts[-1] - ts[0])
        ww = max(4, int(round(WIN_SEC * fps)))
        st = max(1, int(round(STRIDE_SEC * fps)))
        Xl = []
        for s in range(0, n - ww + 1, st):
            e = s + ww - 1
            if np.diff(ts[s:e + 1]).max() > 0.5:
                continue
            Xl.append(window_features(rs['csi'], s, e))
        return np.asarray(Xl, np.float32)
    eval_variant("shuffle", f_shuffle)

    print("\n" + "=" * 74)
    print("反事实 3: 时间平移 (整条录制沿时间轴平移 +5s / +10s)")
    print("  若性能不降 -> 模型学的是'大致节奏', 不是'精确时间对应'")
    print("=" * 74)

    def make_shift(r, w, shift_sec):
        ts = r['ts']; n = len(ts)
        fps = (n - 1) / float(ts[-1] - ts[0])
        ww = max(4, int(round(WIN_SEC * fps)))
        st = max(1, int(round(STRIDE_SEC * fps)))
        shift = int(round(shift_sec * fps))
        Xl, Tl = [], []
        for s in range(0, n - ww + 1, st):
            e = s + ww - 1
            if np.diff(ts[s:e + 1]).max() > 0.5:
                continue
            s2 = s + shift
            e2 = e + shift
            if s2 < 0 or e2 >= n:
                continue
            Xl.append(window_features(r['csi'], s2, e2))
            Tl.append(float(ts[e] - ts[0]))
        return np.asarray(Xl, np.float32), np.asarray(Tl)

    for sh in (5.0, 10.0):
        def f_shift(r, w, _sh=sh):
            Xs, Ts = make_shift(r, w, _sh)
            if len(Xs) == 0:
                return None
            # 对齐到原窗口数: 用最近邻匹配时间
            X0, T0 = w[0], w[1]
            idx = np.clip(np.searchsorted(Ts, T0), 0, len(Xs) - 1)
            return Xs[idx]
        eval_variant("shift+%ds" % int(sh), f_shift)

    print("\n" + "=" * 74)
    print("反事实 4: 标签打乱 (每条记录的'在动'标签整体平移 +5s)")
    print("  若性能不降 -> CSI 与动作时间对应关系不成立")
    print("=" * 74)

    def f_label_shift(r, w):
        # 特征不变, 但把真值标签平移 -> 评估时用平移后的真值
        return w[0]
    # 特殊处理: 直接在评估层平移真值
    rows = []
    for r, w in te:
        X, T, E, M = w
        shift = int(round(5.0 * (len(r['ts']) - 1) / float(r['ts'][-1] - r['ts'][0])))
        true_bin = np.zeros(len(M), bool)
        src = M > 0.5
        for i in range(len(M)):
            j = i - shift
            if 0 <= j < len(M):
                true_bin[i] = src[j]
        ev_true = events_from_bool(true_bin, T)
        p = rf_mov.predict(sc.transform(X))
        ev_pred = events_from_bool(p > 0.5, T)
        mt = match_events_strict(ev_true, ev_pred)
        f1, p_, r_ = window_f1(p > 0.5, true_bin)
        rows.append(dict(ev_recall=mt['recall'], ev_prec=mt['precision'],
                         ev_f1=mt['f1'], bnd=mt['bnd_mean'], bnd_rel=mt['bnd_rel'],
                         win_f1=f1, win_p=p_, win_r=r_))
    out = dict(tag='label_shift+5s',
               ev_recall=_nanmean([x['ev_recall'] for x in rows]),
               ev_prec=_nanmean([x['ev_prec'] for x in rows]),
               ev_f1=_nanmean([x['ev_f1'] for x in rows]),
               bnd_err=_nanmean([x['bnd'] for x in rows]),
               bnd_rel=_nanmean([x['bnd_rel'] for x in rows]),
               win_f1=_nanmean([x['win_f1'] for x in rows]),
               win_p=_nanmean([x['win_p'] for x in rows]),
               win_r=_nanmean([x['win_r'] for x in rows]),
               act_acc=float('nan'))
    results['label_shift+5s'] = out
    print("\n[label_shift+5s]")
    print("  事件级(IoU>=0.5): 召回 %.3f 精确 %.3f F1 %.3f | 边界误差 %.2f s (相对段长 %.2f)"
          % (out['ev_recall'], out['ev_prec'], out['ev_f1'],
             out['bnd_err'], out['bnd_rel']))
    print("  逐窗在动判别: F1 %.3f (P %.3f R %.3f)" %
          (out['win_f1'], out['win_p'], out['win_r']))

    with open(osp.join(OUT, "summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(dict(results=results, per_record=rows_real,
                       n_train=len(Xtr), n_test_rec=len(te)),
                  f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % OUT)


if __name__ == "__main__":
    main()
