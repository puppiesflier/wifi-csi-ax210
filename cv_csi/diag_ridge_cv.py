#!/usr/bin/env python3
"""诊断 3 (更稳健): 用 Ridge 交叉验证 R² 回答"感受野要多大"。

为什么换指标
------------
上一个诊断用"192 维里取最大 |r|", 有严重的**维度选择偏差**:
维度越多、样本越少, 越容易偶然出现高相关。native 的 diffstd 随 L 非单调
(L=8: 0.419, L=31: 0.272, L=550: 0.468) 就是这个偏差的表现。

Ridge 交叉验证 R² 没有这个问题: 特征必须对**所有**样本都有预测力才算高,
而且它直接对应最终任务 (CSI -> 姿态回归) 能做到什么。

做法
----
固定 2s 窗口, 特征 = 尾部 L 帧的多尺度聚合:
    last      末帧
    mean      窗口平均
    dstd      逐帧差分的标准差 (幅度)
    pdstd     逐帧差分的标准差 (相位)
    dmean     逐帧差分的均值
目标 = 该窗口末帧姿态的**规范化坐标全部 30 个数** (15 点 x 2)
交叉验证: 5-fold, 按"受试者"分组留出 (train=受试者1+2, test=受试者3)
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing

WINDOW = 2.0


def build_windows(recs, window_sec, stride_sec):
    out = []
    for r in recs:
        ts = r['ts']
        lts = r['label_ts']
        mask_lab = r['mask_lab']
        lt0 = float(lts[0])
        for ba, bb in r['bouts']:
            a0, b0 = ba + lt0, bb + lt0
            k = 0
            while True:
                a = a0 + k * stride_sec
                b = a + window_sec
                if b > b0 + 1e-9:
                    break
                k += 1
                i0 = int(np.searchsorted(ts, a, side="left"))
                i1 = int(np.searchsorted(ts, b, side="right")) - 1
                if i1 - i0 + 1 < 4:
                    continue
                jl = int(np.clip(np.searchsorted(lts, b, side="right") - 1,
                                 0, len(lts) - 1))
                if not mask_lab[jl].any():
                    continue
                out.append((r, i0, i1, jl))
    return out


def tail_features(seg, L):
    tail = seg[-L:]
    mag = tail[:, :192]
    d = np.diff(mag, axis=0)
    ph = tail[:, 192:] if tail.shape[1] > 192 else None
    dp = np.diff(ph, axis=0) if ph is not None else None
    feats = [tail[-1][:192], mag.mean(axis=0), mag.std(axis=0)]
    if len(d) > 1:
        feats += [d.std(axis=0), np.abs(d).mean(axis=0)]
    else:
        feats += [np.zeros(192), np.zeros(192)]
    if dp is not None and len(dp) > 1:
        feats += [dp.std(axis=0), np.abs(dp).mean(axis=0)]
    else:
        feats += [np.zeros(192), np.zeros(192)]
    return np.concatenate(feats)


def ridge_cv_r2(X, Y, groups, n_splits=5,
                alphas=(1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7)):
    """按 group 做 K-fold, 选最优 alpha, 返回整体 R²。

    ⚠️ 特征维度可能远大于样本数 (1344 维 vs 192 样本), 必须把 alpha 的
    搜索范围拉到足够大, 否则最优 alpha 会顶在上限, 结论失真。
    """
    ug = sorted(set(groups))
    if len(ug) < 2:
        return float('nan'), None, 0
    best = (-1e18, None, 0)
    for alpha in alphas:
        preds = np.full_like(Y, np.nan)
        for k in range(min(n_splits, len(ug))):
            te_g = ug[k % len(ug)]
            te = np.array([g == te_g for g in groups])
            tr = ~te
            if tr.sum() < 10 or te.sum() < 1:
                continue
            Xtr, Ytr = X[tr], Y[tr]
            mu = Xtr.mean(axis=0)
            sd = np.maximum(Xtr.std(axis=0), 1e-6)
            A = (Xtr - mu) / sd
            A = np.hstack([A, np.ones((len(A), 1))])
            d = A.shape[1]
            R = alpha * np.eye(d)
            R[-1, -1] = 0
            try:
                W = np.linalg.solve(A.T @ A + R, A.T @ Ytr)
            except np.linalg.LinAlgError:
                continue
            B = np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))])
            preds[te] = B @ W
        m = np.isfinite(preds).all(axis=1)
        if m.sum() < 10:
            continue
        ss_res = float(((preds[m] - Y[m]) ** 2).sum())
        ss_tot = float(((Y[m] - Y[m].mean(axis=0)) ** 2).sum())
        r2 = 1 - ss_res / max(ss_tot, 1e-12)
        if r2 > best[0]:
            best = (r2, alpha, int(m.sum()))
    return best[0], best[1], best[2]


print("=" * 100)
print("诊断 3: Ridge 交叉验证 R² (目标=窗口末帧的 30 个规范化坐标)")
print("  切分: 按受试者留出 (train=受试者1+2, test=受试者3)")
print("=" * 100)

for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag_phase")
    tr, va, te = split_scheme_b(recs)
    wins = build_windows(tr, WINDOW, 0.5)
    fps = tr[0]['fps']
    Ls = [8, 15, 31, 55, 110, 220, 550] if source == "native" else [8, 15, 31, 40]
    print("\n--- 源=%s (帧间隔 %.2f ms, 训练窗口 %d)" % (
        source, 1000.0 / fps, len(wins)))
    print("  %-6s %-12s %-12s %-10s" % ("L帧", "物理时长", "R²", "最优alpha"))
    for L in Ls:
        X, Y, G = [], [], []
        for r, i0, i1, jl in wins:
            X.append(tail_features(r['X'][i0:i1 + 1], L))
            kp = r['kps_lab'][jl]
            mk = r['mask_lab'][jl]
            v = np.where(mk[..., None], kp, 0.0)
            Y.append(v.reshape(-1))
            G.append(r['subject'])
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64)
        G = np.asarray(G)
        r2, alpha, n = ridge_cv_r2(X, Y, G)
        print("  %-6d %-12s %-12.4f %-10s (n=%d, 特征 %d 维)"
              % (L, "%.0f ms" % (L * 1000.0 / fps), r2, alpha, n, X.shape[1]))

print("\n" + "=" * 100)
print("参照: mean_pose 基线的 R² (所有预测都等于训练集均值)")
print("=" * 100)
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag_phase")
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    wins = build_windows(tr, WINDOW, 0.5)
    Y, G = [], []
    for r, i0, i1, jl in wins:
        kp = r['kps_lab'][jl]
        mk = r['mask_lab'][jl]
        Y.append(np.where(mk[..., None], kp, 0.0).reshape(-1))
        G.append(r['subject'])
    Y = np.asarray(Y, np.float64); G = np.asarray(G)
    # 组内均值基线: 用训练 fold 的均值预测留出 fold
    ug = sorted(set(G.tolist()))
    preds = np.full_like(Y, np.nan)
    for k in range(len(ug)):
        te = np.array([g == ug[k] for g in G])
        trm = ~te
        preds[te] = Y[trm].mean(axis=0)
    m = np.isfinite(preds).all(axis=1)
    ss_res = float(((preds[m] - Y[m]) ** 2).sum())
    ss_tot = float(((Y[m] - Y[m].mean(axis=0)) ** 2).sum())
    print("  %-8s R² = %.4f" % (source, 1 - ss_res / ss_tot))
