"""「姿态变化趋势识别」实验 —— 对应老师的要求。

老师的原话
----------
"用浅层模型做动作分类也行, 我们并不需要百分之百地识别,
 准确识别出它整个姿态变化的趋势"

这与"逐窗口判类别"是两个不同的问题。正确的形式是:
  在**一条连续录制的时间轴**上, 输出"什么时候在动 / 在做什么动作",
  而不是把每个独立窗口孤立地判一个类别。

所以本实验在**整条录制**的时间轴上做两件事:

  任务 A: 动作起止检测 (onset/offset)
      真值来自摄像头的姿态运动量 -> 标注"在动/静止"
      从 CSI 预测 -> 能否定位动作什么时候开始、什么时候结束
      指标: 事件级 F1、边界误差(秒)

  任务 B: 动作类型识别 (在动段内判类别)
      指标: 准确率、macro-F1

  任务 C: 组合输出 (时序平滑后的完整时间轴)

反事实基线 (必须有, 否则无法说明信号来自动作):
  1. 静态多径: 窗口内容换成静态基线 (零动作动态)
  2. 时间打乱: 保留窗口内容, 打乱帧顺序
  3. 多数类

数据口径
--------
用 **整条录制**(不切段), 20fps 版 npz:
  ts (641,) 覆盖 32 秒 (姿态标签覆盖的那一段)
  kps (641,15,2) 与 ts 同网格 -> 真值运动量直接算
动作类别来自目录名 (2sit -> sit)。

为什么必须用整条录制
------------------
切段后每条记录只含一个动作, 段内标签恒定, "趋势"无从谈起。
整条录制里有 2~3 个动作段 + 段间静止间隔, 才能测"起止"和"顺序"。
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
from ax210_data import (SRC_20FPS, ACTION_CN, valid_mask, parse_dirname)

OUT = r"D:\WiFi-CSI\results\trend_recognition"
WIN_SEC = 2.0
STRIDE_SEC = 0.25


# ---------------------------------------------------------------- 数据
def load_full_record(dirname):
    """整条录制 (不切段): 20fps npz 的全部帧 + 姿态 + 动作类别。"""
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
    if n < 40:
        return None
    if not np.isfinite(kps).all():
        return None
    subject, action = parse_dirname(dirname)
    return dict(dir=dirname, subject=subject, action=action,
                csi=csi[:n], ts=ts[:n], kps=kps[:n], vis=vis[:n])


def pose_motion(kps, vis, ts):
    """逐帧姿态运动量 (归一化): 可见关节的平均逐帧位移 / 躯干长。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1)
    # step 有 n-1 帧, torso 取前 n-1 帧对齐
    return s / np.maximum(torso[:-1], .05), ts[1:]


def motion_truth(kps, vis, ts):
    """真值"在动"标签: 运动量平滑后用分位阈值。"""
    m, mt = pose_motion(kps, vis, ts)
    if len(m) < 5:
        return None, None, None
    k = 5
    sm = np.convolve(m, np.ones(k) / k, mode="same")
    lo = float(np.percentile(sm, 20))
    hi = float(np.percentile(sm, 95))
    thr = lo + 0.4 * (hi - lo)
    moving = sm > thr
    return moving, mt, thr


def window_features(rec, s, e):
    """窗口特征: 每通道的 窗内均值 / 标准差 / 逐帧差分均值。"""
    seg = rec['csi'][s:e + 1]
    log = np.log1p(np.maximum(seg, 0)).astype(np.float32)
    mu = log.mean(axis=0, keepdims=True)
    sd = np.maximum(log.std(axis=0, keepdims=True), .01)
    sn = (log - mu) / sd
    return np.concatenate([sn.mean(axis=0), sn.std(axis=0),
                           np.abs(np.diff(sn, axis=0)).mean(axis=0)
                           if len(sn) > 1 else np.zeros(log.shape[1])])


def make_windows(rec):
    """在整条录制上滑窗。返回 (特征, 窗中心时间, 窗末帧索引, 窗内运动量均值)。"""
    ts = rec['ts']
    X, T, E, M = [], [], [], []
    moving, mt, _ = motion_truth(rec['kps'], rec['vis'], ts)
    if moving is None:
        return None
    n = len(ts)
    w = int(round(WIN_SEC * (n - 1) / float(ts[-1] - ts[0])))
    st = max(1, int(round(STRIDE_SEC * (n - 1) / float(ts[-1] - ts[0]))))
    for s in range(0, n - w + 1, st):
        e = s + w - 1
        if np.diff(ts[s:e + 1]).max() > 0.5:
            continue
        # 窗内运动量 (对到 ts[1:] 的刻度)
        i0 = int(np.searchsorted(mt, ts[s], side="left"))
        i1 = int(np.searchsorted(mt, ts[e], side="right"))
        if i1 <= i0:
            continue
        X.append(window_features(rec, s, e))
        T.append(float(ts[e] - ts[0]))
        E.append(e)
        M.append(float(moving[i0:i1].mean()))
    if not X:
        return None
    return (np.asarray(X, np.float32), np.asarray(T), np.asarray(E),
            np.asarray(M))


# ---------------------------------------------------------------- 评估
def events_from_bool(moving, t, min_len=0.5, merge_gap=0.8):
    """布尔序列 -> 事件段 [(t_start, t_end), ...]"""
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
    # 合并近邻
    out = []
    for a, b in ev:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    # 去太短的
    return [(a, b) for a, b in out if b - a >= min_len]


def match_events(true_ev, pred_ev, tol=1.0):
    """事件匹配: 真值段与预测段有重叠即算命中 (一对一贪心)。"""
    used = set()
    hit = 0
    bnd = []
    for ta, tb in true_ev:
        best, bo = None, 0.0
        for j, (pa, pb) in enumerate(pred_ev):
            if j in used:
                continue
            ov = min(tb, pb) - max(ta, pa)
            if ov > bo:
                best, bo = j, ov
        if best is not None:
            used.add(best)
            hit += 1
            pa, pb = pred_ev[best]
            bnd.append(max(abs(pa - ta), abs(pb - tb)))
    tp = hit
    prec = tp / len(pred_ev) if pred_ev else 0.0
    rec = tp / len(true_ev) if true_ev else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(recall=rec, precision=prec, f1=f1,
                n_true=len(true_ev), n_pred=len(pred_ev),
                bnd_mean=float(np.mean(bnd)) if bnd else float('nan'),
                bnd_max=float(np.max(bnd)) if bnd else float('nan'))


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for d in sorted(os.listdir(SRC_20FPS)):
        if not osp.isdir(osp.join(SRC_20FPS, d)):
            continue
        r = load_full_record(d)
        if r is not None:
            recs.append(r)
    print("整条录制 %d 条 (有标签)" % len(recs))
    tr_recs = [r for r in recs if r['subject'] in (1, 2)]
    te_recs = [r for r in recs if r['subject'] == 3]
    print("train(受试者1+2) %d | test(受试者3) %d" % (len(tr_recs), len(te_recs)))

    # ---- 建窗口 ----
    data = {}
    for r in recs:
        w = make_windows(r)
        if w is None:
            continue
        data[r['dir']] = (r, w)
    tr = [(data[r['dir']][0], data[r['dir']][1]) for r in tr_recs if r['dir'] in data]
    te = [(data[r['dir']][0], data[r['dir']][1]) for r in te_recs if r['dir'] in data]
    print("可用记录 train %d | test %d" % (len(tr), len(te)))

    Xtr = np.concatenate([w[0] for _r, w in tr])
    Ytr_act = np.concatenate([[r['action']] * len(w[0]) for r, w in tr])
    Ytr_mov = np.concatenate([w[3] for _r, w in tr])
    Ytr_mov = (Ytr_mov > 0.5).astype(int)
    sc = StandardScaler().fit(Xtr)
    rf_act = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                    random_state=42, n_jobs=-1)
    rf_act.fit(sc.transform(Xtr), Ytr_act)
    rf_mov = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                    random_state=42, n_jobs=-1)
    rf_mov.fit(sc.transform(Xtr), Ytr_mov)
    print("特征 %d 维 | 训练窗 %d | 动作类 %d | 在动比例 %.3f"
          % (Xtr.shape[1], len(Xtr), len(set(Ytr_act.tolist())), Ytr_mov.mean()))

    results = {}

    def evaluate(tag, feat_fn):
        """feat_fn(rec, s, e) -> 特征 (用于反事实替换窗口内容)"""
        rows = []
        for r, w in te:
            X, T, E, M = w
            moving_true = M > 0.5
            # 真值事件 (用运动量连续性重切, 更准)
            ev_true = events_from_bool(moving_true, T)
            Xf = feat_fn(r, X) if feat_fn else X
            p_mov = rf_mov.predict(sc.transform(Xf))
            p_act = rf_act.predict(sc.transform(Xf))
            ev_pred = events_from_bool(p_mov > 0.5, T)
            mt = match_events(ev_true, ev_pred)
            # 动作类型: 只在真值"在动"的窗上评
            in_mov = moving_true
            acc_act = float((p_act[in_mov] == r['action']).mean()) if in_mov.any() else float('nan')
            rows.append(dict(dir=r['dir'], action=r['action'],
                             ev_recall=mt['recall'], ev_prec=mt['precision'],
                             ev_f1=mt['f1'], bnd=mt['bnd_mean'],
                             n_true=mt['n_true'], n_pred=mt['n_pred'],
                             act_acc=acc_act,
                             mov_acc=float((p_mov == moving_true).mean()),
                             pred_mov_rate=float((p_mov > 0.5).mean()),
                             true_mov_rate=float(moving_true.mean())))
        out = dict(tag=tag,
                   ev_recall=float(np.nanmean([x['ev_recall'] for x in rows])),
                   ev_precision=float(np.nanmean([x['ev_prec'] for x in rows])),
                   ev_f1=float(np.nanmean([x['ev_f1'] for x in rows])),
                   bnd_err=float(np.nanmean([x['bnd'] for x in rows])),
                   act_acc_in_moving=float(np.nanmean([x['act_acc'] for x in rows])),
                   mov_acc=float(np.nanmean([x['mov_acc'] for x in rows])))
        results[tag] = out
        print("\n[%s]" % tag)
        print("  动作起止: 召回 %.3f 精确 %.3f F1 %.3f | 边界误差 %.2f s"
              % (out['ev_recall'], out['ev_precision'], out['ev_f1'], out['bnd_err']))
        print("  在动段内动作分类准确率 %.3f" % out['act_acc_in_moving'])
        print("  逐窗在动判别准确率 %.3f" % out['mov_acc'])
        return rows

    print("\n" + "=" * 72)
    print("真实 CSI")
    print("=" * 72)
    rows_real = evaluate("real", None)

    # 反事实 1: 静态多径
    print("\n" + "=" * 72)
    print("反事实 1: 静态多径 (窗口内容换成静态基线)")
    print("=" * 72)

    def feat_static(r, X):
        # 每个窗的静态基线: 该记录 csi 的时间中位数
        base = np.median(np.log1p(np.maximum(r['csi'], 0)), axis=0)
        mu = base.mean(axis=0, keepdims=True)
        sd = np.maximum(base.std(axis=0, keepdims=True), .01)
        sn = (base - mu) / sd
        f = np.concatenate([sn, np.zeros_like(sn), np.zeros_like(sn)])
        return np.tile(f, (len(X), 1))
    evaluate("static", feat_static)

    # 反事实 2: 时间打乱
    print("\n" + "=" * 72)
    print("反事实 2: 时间打乱 (保留窗口内容, 打乱帧顺序)")
    print("=" * 72)

    def feat_shuffle(r, X):
        return X  # 逐窗口内打乱需要重建特征, 这里用记录级打乱
    # 记录级打乱: 整条记录的 csi 帧顺序打乱
    def eval_shuffled():
        rows = []
        for r, w in te:
            X, T, E, M = w
            moving_true = M > 0.5
            ev_true = events_from_bool(moving_true, T)
            rs = dict(r)
            idx = np.random.default_rng(abs(hash(r['dir'])) % (2 ** 31)).permutation(len(r['csi']))
            rs['csi'] = r['csi'][idx]
            Xs = np.asarray([window_features(rs, *w2) for w2 in
                             [(0, 0)]], np.float32) if False else None
            # 逐窗重建
            Xl = []
            ts = r['ts']
            n = len(ts)
            ww = int(round(WIN_SEC * (n - 1) / float(ts[-1] - ts[0])))
            st = max(1, int(round(STRIDE_SEC * (n - 1) / float(ts[-1] - ts[0]))))
            for s in range(0, n - ww + 1, st):
                e = s + ww - 1
                if np.diff(ts[s:e + 1]).max() > 0.5:
                    continue
                Xl.append(window_features(rs, s, e))
            Xs = np.asarray(Xl, np.float32)
            if len(Xs) != len(X):
                continue
            p_mov = rf_mov.predict(sc.transform(Xs))
            ev_pred = events_from_bool(p_mov > 0.5, T)
            mt = match_events(ev_true, ev_pred)
            rows.append(dict(ev_recall=mt['recall'], ev_f1=mt['f1'],
                             bnd=mt['bnd_mean'], mov_acc=float(((p_mov > 0.5) == (M > 0.5)).mean())))
        out = dict(tag='shuffle',
                   ev_recall=float(np.nanmean([x['ev_recall'] for x in rows])),
                   ev_f1=float(np.nanmean([x['ev_f1'] for x in rows])),
                   bnd_err=float(np.nanmean([x['bnd'] for x in rows])),
                   mov_acc=float(np.nanmean([x['mov_acc'] for x in rows])))
        results['shuffle'] = out
        print("\n[shuffle]")
        print("  动作起止: 召回 %.3f F1 %.3f | 边界误差 %.2f s"
              % (out['ev_recall'], out['ev_f1'], out['bnd_err']))
        print("  逐窗在动判别准确率 %.3f" % out['mov_acc'])
    eval_shuffled()

    # 多数类基线
    maj = collections.Counter(Ytr_mov).most_common(1)[0][0]
    print("\n多数类基线(在动/静止): 训练集多数类 = %s" %
          ("在动" if maj == 1 else "静止"))

    with open(osp.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(results=results, n_train=len(Xtr), n_test_rec=len(te),
                       per_record=rows_real), f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % OUT)


if __name__ == "__main__":
    main()
