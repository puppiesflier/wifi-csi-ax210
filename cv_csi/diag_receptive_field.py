#!/usr/bin/env python3
"""诊断: 感受野要多大才够?

要回答的问题
------------
原帧率 (3.65ms/帧) 下 TCN 感受野 31 帧只覆盖 113ms, 而标签是 50ms 一帧
-> 模型只看到 2 个标签间隔, 而 20fps 版能看到 31 个。

那么"CSI 特征携带姿态信息"这件事, 需要多长的物理时间才能显现?

做法 (不需要训练, 用闭式统计)
-------------------------------
对每个 (窗口时长 W, 帧率 F) 组合:
  1. 取一个 W 秒的 CSI 窗口
  2. 在窗口内构造若干种"聚合特征":
       last    : 取窗口末帧 (对应 time_mode='last', 模型实际用的)
       mean    : 窗口内平均 (对应 avg_pool)
       diff    : 窗口内逐帧差的统计 (对应 TCN 学到的变化量)
       dmean   : 逐帧差再平均
  3. 与窗口末帧的**姿态标签**算相关系数
  4. 也与"姿态偏离 mean_pose 的程度"算相关

若某个 (W, F) 组合的相关性显著更高, 说明该配置确实带更多姿态信息。

关键: 所有组合都**逐窗口**计算, 样本量相同 (都是同一批窗口),
不涉及样本量偏差。
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing

np.set_printoptions(precision=4, suppress=True)


def build_windows(recs, window_sec, stride_sec):
    """按 bout 切窗, 返回 (窗口特征列表, 窗口末帧标签列表, 标签轴列表)。"""
    out = []
    for r in recs:
        ts = r['ts']
        lts = r['label_ts']
        kps_lab = r['kps_lab']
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


def agg_features(seg):
    """窗口内的聚合特征集。"""
    d = np.diff(seg, axis=0)
    return {
        'last': seg[-1],
        'mean': seg.mean(axis=0),
        'std': seg.std(axis=0),
        'diffmean': np.abs(d).mean(axis=0) if len(d) else seg[-1],
        'diffstd': d.std(axis=0) if len(d) else np.zeros(seg.shape[1]),
        'dlast': d[-1] if len(d) else seg[-1],
    }


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return float('nan'), 0
    if a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return float('nan'), int(m.sum())
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


print("=" * 100)
print("诊断 1: 聚合特征 vs 姿态偏离 mean_pose 的相关性")
print("  (窗口末帧的姿态偏离作为'该窗口有多动'的标量)")
print("=" * 100)

CONFIGS = []
for source, fps in (("20fps", 20.0), ("native", 275.0)):
    for W in (0.5, 1.0, 2.0, 4.0, 8.0):
        CONFIGS.append((source, W))

cache = {}
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    cache[source] = (tr, prep)

results = {}
for source, W in CONFIGS:
    tr, prep = cache[source]
    wins = build_windows(tr, W, max(0.25, W / 4))
    if len(wins) < 20:
        print("  %-8s W=%.1fs 窗口太少 (%d), 跳过" % (source, W, len(wins)))
        continue
    mean_pose = prep['mean_pose']
    feats = {k: [] for k in ('last', 'mean', 'std', 'diffmean', 'diffstd', 'dlast')}
    devs = []
    for r, i0, i1, jl in wins:
        seg = r['X'][i0:i1 + 1]
        f = agg_features(seg)
        for k in feats:
            feats[k].append(f[k])
        kp = r['kps_lab'][jl]
        mk = r['mask_lab'][jl]
        dev = np.linalg.norm(kp - mean_pose, axis=-1)
        devs.append(np.where(mk, dev, np.nan).max())
    devs = np.array(devs)
    n_raw = np.median([i1 - i0 + 1 for r, i0, i1, jl in wins])
    for k in feats:
        F = np.array(feats[k])
        # 特征是 192 维, 与标量 dev 求相关 -> 取各维中最大的 |r| (最优维度)
        cs = []
        for d in range(F.shape[1]):
            c, _ = corr(F[:, d], devs)
            cs.append(c)
        cs = np.array(cs, np.float64)
        best = float(np.nanmax(np.abs(cs)))
        results[(source, W, k)] = best
    print("  %-8s W=%4.1fs  窗口 %4d  原始帧/窗 %4.0f" % (
        source, W, len(wins), n_raw), flush=True)

print("\n%-8s %6s %10s %10s %10s %10s %10s %10s" % (
    "源", "W(s)", "last", "mean", "std", "diffmean", "diffstd", "dlast"))
print("-" * 82)
for source, W in CONFIGS:
    if (source, W, 'last') not in results:
        continue
    row = [results.get((source, W, k), float('nan')) for k in
           ('last', 'mean', 'std', 'diffmean', 'diffstd', 'dlast')]
    print("%-8s %6.1f %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f" % (
        source, W, *row))

print("\n" + "=" * 100)
print("诊断 2: 同一 W 下, 20fps vs native 的对比 (逐聚合方式)")
print("=" * 100)
Ws = sorted(set(W for s, W in CONFIGS))
for W in Ws:
    a = {k: results.get(('20fps', W, k), np.nan) for k in
         ('last', 'mean', 'std', 'diffmean', 'diffstd', 'dlast')}
    b = {k: results.get(('native', W, k), np.nan) for k in
         ('last', 'mean', 'std', 'diffmean', 'diffstd', 'dlast')}
    print("\n  W = %.1f s" % W)
    for k in a:
        d = b[k] - a[k]
        print("    %-9s 20fps %+.4f | native %+.4f | Δ %+.4f" % (k, a[k], b[k], d))
