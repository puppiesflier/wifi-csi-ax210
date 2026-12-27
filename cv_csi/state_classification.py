"""离散状态分类 —— 老师要的主线。

老师原话: "将连续姿态识别转化为离散状态分类问题(如站起、坐下、跌倒、走动)"
       + "我们并不需要百分百的识别出它整个姿态变化的趋势"

所以目标是: 把 12 个细动作合并成**少数几个粗粒度状态**, 判对就行,
不追求逐帧精确姿态。

状态设计 (按老师举的例子 + 我们数据里样本足够的)
-----------------------------------------------
    STAND   静止/站立类: stand, sit(坐着也算静止姿态), bend(弯腰是静态姿势)
    WALK    走动类:     front_walk, left_and_right_walk, left_turn, right_turn
    ARM     上肢动作:   both_lift, left_lift, right_lift
    SQUAT   下蹲类:     squat
    LIE     躺下:       lie

评估 (三档, 越靠前越粗):
    1. 二分类:  在动 vs 静止        <- 老师说的"跌倒检测"最关心的
    2. 三分类:  静止 / 走动 / 其他动作
    3. 五分类:  上面五个状态
每个都报: 准确率、macro-F1、以及**三条反事实基线**
    - 静态多径 (窗口内容换成静态基线)
    - 时间打乱 (整条录制帧序打乱)
    - 多数类
这样才能说明信号来自人体动作。

同时输出: 每条录制的时间轴 (真值 vs 预测), 直接可视化"趋势"。
"""
import collections
import csv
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

OUT = r"D:\WiFi-CSI\results\state_classification"

# 细动作 -> 粗状态
STATE_MAP = {
    "stand": "STAND", "sit": "STAND", "bend": "STAND",
    "front_walk": "WALK", "left_and_right_walk": "WALK",
    "left_turn": "WALK", "right_turn": "WALK",
    "both_lift": "ARM", "left_lift": "ARM", "right_lift": "ARM",
    "squat": "SQUAT",
    "lie": "LIE",
}
STATE_CN = {"STAND": "静止/站坐", "WALK": "走动/转身", "ARM": "抬手上肢",
            "SQUAT": "蹲站", "LIE": "躺下"}
# 二分类: 只有"躺着"算异常, 其余算正常
BINARY = {"LIE": 1}
# 三分类: 静止 / 走动 / 其他
TERTIARY = {"STAND": 0, "WALK": 1, "ARM": 2, "SQUAT": 2, "LIE": 2}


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
                state=STATE_MAP.get(action, "OTHER"),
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
    sm = np.convolve(m, np.ones(5) / 5, mode="same")
    lo = float(np.percentile(sm, 20))
    hi = float(np.percentile(sm, 95))
    return (sm > lo + 0.4 * (hi - lo)), ts[1:]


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
    w = max(4, int(round(2.0 * fps)))
    st = max(1, int(round(0.25 * fps)))
    X, T, M = [], [], []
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
        M.append(float(moving[i0:i1].mean()))
    if not X:
        return None
    return np.asarray(X, np.float32), np.asarray(T), np.asarray(M)


def macro_f1(y, p, classes):
    fs = []
    for c in classes:
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        fs.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(fs))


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
    print("状态分布 (train):", dict(collections.Counter(
        r['state'] for r in tr_recs)))

    data = {}
    for r in recs:
        w = make_windows(r)
        if w is not None:
            data[r['dir']] = (r, w)
    tr = [(data[r['dir']][0], data[r['dir']][1]) for r in tr_recs if r['dir'] in data]
    te = [(data[r['dir']][0], data[r['dir']][1]) for r in te_recs if r['dir'] in data]
    print("可用记录 train %d | test %d" % (len(tr), len(te)))

    Xtr = np.concatenate([w[0] for _r, w in tr])
    Ytr_state = np.concatenate([[r['state']] * len(w[0]) for r, w in tr])
    Ytr_mov = (np.concatenate([w[2] for _r, w in tr]) > 0.5).astype(int)
    sc = StandardScaler().fit(Xtr)

    models = {}
    # 1) 二分类: 在动 vs 静止 (用运动量真值)
    models['binary_moving'] = (RandomForestClassifier(
        n_estimators=600, min_samples_leaf=2, random_state=42, n_jobs=-1),
        Ytr_mov)
    # 2) 三分类
    models['tertiary'] = (RandomForestClassifier(
        n_estimators=600, min_samples_leaf=2, random_state=42, n_jobs=-1),
        np.array([TERTIARY[s] for s in Ytr_state]))
    # 3) 五分类
    models['five'] = (RandomForestClassifier(
        n_estimators=600, min_samples_leaf=2, random_state=42, n_jobs=-1),
        Ytr_state)
    for k, (m, y) in models.items():
        m.fit(sc.transform(Xtr), y)

    results = {}

    def evaluate(tag, X_of_rec):
        rows = []
        for r, w in te:
            X, T, M = w
            Xf = X_of_rec(r, w)
            if Xf is None or len(Xf) != len(X):
                continue
            Z = sc.transform(Xf)
            true_mov = (M > 0.5)
            out = dict(dir=r['dir'], state=r['state'])
            # 二分类
            p = models['binary_moving'][0].predict(Z)
            tp = int(((p == 1) & true_mov).sum())
            fp = int(((p == 1) & ~true_mov).sum())
            fn = int(((p == 0) & true_mov).sum())
            tn = int(((p == 0) & ~true_mov).sum())
            prec = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
            out['bin_f1'] = 2 * prec * rc / max(prec + rc, 1e-9)
            out['bin_acc'] = (tp + tn) / max(len(p), 1)
            # 三分类
            yt = np.array([TERTIARY[s] for s in
                           [r['state']] * len(X)])
            pt = models['tertiary'][0].predict(Z)
            out['ter_acc'] = float((pt == yt).mean())
            # 五分类
            ys = np.array([r['state']] * len(X))
            ps = models['five'][0].predict(Z)
            out['five_acc'] = float((ps == ys).mean())
            out['five_f1'] = macro_f1(ys, ps, sorted(set(Ytr_state.tolist())))
            out['T'] = T
            out['true_mov'] = true_mov
            out['pred_mov'] = p == 1
            out['pred_state'] = ps
            rows.append(out)
        agg = dict(tag=tag,
                   bin_f1=_nm([x['bin_f1'] for x in rows]),
                   bin_acc=_nm([x['bin_acc'] for x in rows]),
                   ter_acc=_nm([x['ter_acc'] for x in rows]),
                   five_acc=_nm([x['five_acc'] for x in rows]),
                   five_f1=_nm([x['five_f1'] for x in rows]))
        results[tag] = agg
        print("\n[%s]" % tag)
        print("  二分类(在动/静止): F1 %.3f 准确 %.3f" % (agg['bin_f1'], agg['bin_acc']))
        print("  三分类(静止/走动/其他): 准确 %.3f" % agg['ter_acc'])
        print("  五分类(5 个状态): 准确 %.3f  macro-F1 %.3f"
              % (agg['five_acc'], agg['five_f1']))
        return rows

    def _nm(v):
        a = np.asarray(v, np.float64)
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else float('nan')

    print("\n" + "=" * 74)
    print("真实 CSI")
    print("=" * 74)
    rows_real = evaluate("real", lambda r, w: w[0])

    print("\n" + "=" * 74)
    print("反事实 1: 静态多径")
    print("=" * 74)

    def f_static(r, w):
        base = np.median(np.log1p(np.maximum(r['csi'], 0)), axis=0)
        mu = base.mean(axis=0, keepdims=True)
        sd = np.maximum(base.std(axis=0, keepdims=True), .01)
        sn = (base - mu) / sd
        return np.tile(np.concatenate([sn, np.zeros_like(sn), np.zeros_like(sn)]),
                       (len(w[0]), 1))
    evaluate("static", f_static)

    print("\n" + "=" * 74)
    print("反事实 2: 时间打乱 (整条录制帧序打乱)")
    print("=" * 74)

    def f_shuffle(r, w):
        rng = np.random.default_rng(abs(hash(r['dir'])) % (2 ** 31))
        rs = dict(r); rs['csi'] = r['csi'][rng.permutation(len(r['csi']))]
        ts = r['ts']; n = len(ts)
        fps = (n - 1) / float(ts[-1] - ts[0])
        ww = max(4, int(round(2.0 * fps)))
        st = max(1, int(round(0.25 * fps)))
        Xl = []
        for s in range(0, n - ww + 1, st):
            e = s + ww - 1
            if np.diff(ts[s:e + 1]).max() > 0.5:
                continue
            Xl.append(window_features(rs['csi'], s, e))
        return np.asarray(Xl, np.float32)
    evaluate("shuffle", f_shuffle)

    # 多数类基线
    print("\n" + "=" * 74)
    print("多数类基线")
    print("=" * 74)
    te_states = [r['state'] for r, _w in te]
    te_mov = []
    for r, w in te:
        te_mov += list(w[2] > 0.5)
    te_mov = np.asarray(te_mov)
    print("  二分类多数类基线: %.3f" % max(te_mov.mean(), 1 - te_mov.mean()))
    print("  五分类多数类基线: %.3f"
          % (max(collections.Counter(te_states).values()) / len(te_states)))

    # 逐状态报告
    print("\n" + "=" * 74)
    print("五分类逐状态 (真实 CSI, 受试者3)")
    print("=" * 74)
    ys_all = np.concatenate([[r['state']] * len(w[0]) for r, w in te])
    ps_all = np.concatenate([x['pred_state'] for x in rows_real])
    print("%-12s %6s %8s %8s %8s" % ("状态", "n", "精确", "召回", "F1"))
    print("-" * 52)
    for s in sorted(set(ys_all.tolist())):
        m = ys_all == s
        tp = int(((ps_all == s) & m).sum())
        fp = int(((ps_all == s) & ~m).sum())
        fn = int(((ps_all != s) & m).sum())
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        print("%-12s %6d %8.3f %8.3f %8.3f"
              % (STATE_CN.get(s, s), m.sum(), pr, rc,
                 2 * pr * rc / max(pr + rc, 1e-9)))

    # 保存时间轴
    np.savez_compressed(osp.join(OUT, "timeline.npz"),
                        **{("t_%d" % i): x['T'] for i, x in enumerate(rows_real)},
                        **{("truemov_%d" % i): x['true_mov'] for i, x in enumerate(rows_real)},
                        **{("predmov_%d" % i): x['pred_mov'] for i, x in enumerate(rows_real)},
                        dirs=np.array([x['dir'] for x in rows_real]),
                        states=np.array([x['state'] for x in rows_real]))
    with open(osp.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(results=results,
                       state_map=STATE_MAP, state_cn=STATE_CN,
                       n_train=len(Xtr), n_test_rec=len(te)),
                  f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % OUT)


if __name__ == "__main__":
    main()
