#!/usr/bin/env python3
"""诊断 4 (决定性): Ridge + PCA 交叉验证, 扫 (窗口时长 W, 尾部长度 L)。

为什么必须这么设计
------------------
上一版 Ridge 用 1344 维原始特征 vs 192 个样本 -> 严重过拟合, R² 全负。
修正:
  * PCA 降到 30 维 (在**训练 fold 内**拟合, 避免信息泄漏)
  * alpha 搜索范围拉到 1e7
  * 特征集固定为: [末帧, 均值, 标准差, 逐帧差分std, 逐帧差分|均值|] x [幅度, 相位]

要回答的问题
------------
模型是 time_mode='last', 输出只由 TCN **最后一个位置**决定,
即只看**感受野内的最后 L 帧**。
  * 20fps  : L=31 帧 = 1550 ms
  * native : L=31 帧 = 112 ms
如果 native 的信息确实更丰富, 那么"尾部 L 帧"越长, R² 应该越高,
且在同物理时长下 native 应该优于 20fps。

输出: R²(W, L) 表, 直接指导 C3 该用什么窗口/帧数/TCN 深度。
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing

N_PCA = 30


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


def agg(seg, L):
    """尾部 L 帧的多尺度聚合特征。"""
    tail = seg[-L:]
    mag = tail[:, :192]
    ph = tail[:, 192:]
    feats = [tail[-1][:192], mag.mean(axis=0), mag.std(axis=0)]
    d = np.diff(mag, axis=0)
    feats += [d.std(axis=0) if len(d) > 1 else np.zeros(192),
              np.abs(d).mean(axis=0) if len(d) > 0 else np.zeros(192)]
    dp = np.diff(ph, axis=0)
    feats += [dp.std(axis=0) if len(dp) > 1 else np.zeros(192),
              np.abs(dp).mean(axis=0) if len(dp) > 0 else np.zeros(192)]
    return np.concatenate(feats)


def ridge_cv_r2(X, Y, groups, alphas=(1e-3, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5)):
    """按 group 留出; PCA 在训练 fold 内拟合。"""
    ug = sorted(set(groups.tolist()))
    best = (-1e18, None)
    for alpha in alphas:
        preds = np.full_like(Y, np.nan)
        for k in range(len(ug)):
            te = np.array([g == ug[k] for g in groups])
            tr = ~te
            if tr.sum() < 20 or te.sum() < 1:
                continue
            mu = X[tr].mean(axis=0)
            sd = np.maximum(X[tr].std(axis=0), 1e-8)
            A = (X[tr] - mu) / sd
            # PCA (训练 fold 内)
            Ac = A - A.mean(axis=0)
            U, S, Vt = np.linalg.svd(Ac, full_matrices=False)
            k = min(N_PCA, len(S))
            P = Vt[:k].T
            Z = Ac @ P
            Zm, Zs = Z.mean(axis=0), np.maximum(Z.std(axis=0), 1e-8)
            Zs = (Zs / sd[:1]) if False else Zs
            Z = (Z - Zm) / Zs
            Ym = Y[tr].mean(axis=0)
            A2 = np.hstack([Z, np.ones((len(Z), 1))])
            d = A2.shape[1]
            R = alpha * np.eye(d)
            R[-1, -1] = 0
            try:
                W = np.linalg.solve(A2.T @ A2 + R, A2.T @ (Y[tr] - Ym))
            except np.linalg.LinAlgError:
                continue
            B = (X[te] - mu) / sd
            B = (B - A.mean(axis=0)) @ P
            B = (B - Zm) / Zs
            B = np.hstack([B, np.ones((len(B), 1))])
            preds[te] = B @ W + Ym
        m = np.isfinite(preds).all(axis=1)
        if m.sum() < 10:
            continue
        ss_res = float(((preds[m] - Y[m]) ** 2).sum())
        ss_tot = float(((Y[m] - Y[m].mean(axis=0)) ** 2).sum())
        r2 = 1 - ss_res / max(ss_tot, 1e-12)
        if r2 > best[0]:
            best = (r2, alpha)
    return best


print("=" * 110)
print("诊断 4: Ridge(PCA-30) 按受试者留出的 R², 目标 = 窗口末帧的 30 个规范化坐标")
print("=" * 110)

WS = [0.5, 1.0, 2.0, 4.0]
LS = {"20fps": [8, 15, 31, 40], "native": [8, 15, 31, 55, 110, 220, 550]}

cache = {}
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag_phase")
    tr, va, te = split_scheme_b(recs)
    cache[source] = (tr, fit_preprocessing(tr))

for source in ("20fps", "native"):
    tr, prep = cache[source]
    fps = tr[0]['fps']
    print("\n" + "#" * 110)
    print("### 源 = %s   (帧间隔 %.2f ms)" % (source, 1000.0 / fps))
    print("#" * 110)
    header = "  %-8s" % "W\\L" + "".join("%-11s" % ("L=%d(%.0fms)" % (L, L * 1000.0 / fps))
                                        for L in LS[source])
    print(header)
    for W in WS:
        wins = build_windows(tr, W, max(0.25, W / 4))
        if len(wins) < 30:
            print("  %-8s 窗口太少 (%d), 跳过" % ("%.1fs" % W, len(wins)))
            continue
        row = "  %-8s" % ("%.1fs" % W)
        for L in LS[source]:
            X, Y, G = [], [], []
            for r, i0, i1, jl in wins:
                X.append(agg(r['X'][i0:i1 + 1], L))
                kp = r['kps_lab'][jl]
                mk = r['mask_lab'][jl]
                Y.append(np.where(mk[..., None], kp, 0.0).reshape(-1))
                G.append(r['subject'])
            X = np.asarray(X, np.float64)
            Y = np.asarray(Y, np.float64)
            G = np.asarray(G)
            r2, alpha = ridge_cv_r2(X, Y, G)
            row += "%-11s" % ("%.4f" % r2)
        print(row + "   (n=%d)" % len(wins))

print("\n" + "=" * 110)
print("参照: 常数基线 (预测=训练 fold 均值) 的 R²")
print("=" * 110)
for source in ("20fps", "native"):
    tr, prep = cache[source]
    wins = build_windows(tr, 2.0, 0.5)
    Y, G = [], []
    for r, i0, i1, jl in wins:
        kp = r['kps_lab'][jl]
        mk = r['mask_lab'][jl]
        Y.append(np.where(mk[..., None], kp, 0.0).reshape(-1))
        G.append(r['subject'])
    Y = np.asarray(Y, np.float64); G = np.asarray(G)
    ug = sorted(set(G.tolist()))
    preds = np.full_like(Y, np.nan)
    for k in range(len(ug)):
        te = np.array([g == ug[k] for g in G])
        preds[te] = Y[~te].mean(axis=0)
    m = np.isfinite(preds).all(axis=1)
    ss_res = float(((preds[m] - Y[m]) ** 2).sum())
    ss_tot = float(((Y[m] - Y[m].mean(axis=0)) ** 2).sum())
    print("  %-8s R² = %.4f  (n=%d)" % (source, 1 - ss_res / ss_tot, len(wins)))
