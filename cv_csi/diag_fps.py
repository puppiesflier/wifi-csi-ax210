#!/usr/bin/env python3
"""诊断: native 帧率的优势到底在哪。

三个问题:
  1. 交付包说"20->275fps 幅度可分性提升 2.6 倍" (Fisher 3.31 -> 8.76),
     但那是"静止 vs 躺下起来"的二分类。本任务是**逐帧姿态回归**,
     可分性提升未必能转化成 PCK 提升。
  2. 逐帧特征与"姿态偏离 mean_pose 程度"的相关性 —— 上一轮在 20fps 下
     frame_diff 只有 +0.133, 这是"信息量瓶颈"的直接证据。
     native 下这个数会不会变?
  3. 分桶平均会不会把高频动态信号一起抹掉?
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing

np.set_printoptions(precision=4, suppress=True)


def frame_features(X):
    """逐帧特征: 相邻帧差分的能量 + 幅度统计。"""
    d = np.diff(X, axis=0)
    return {
        'frame_diff': np.abs(d).mean(axis=1),
        'std_amp': X.std(axis=1),
        'mean_amp': X.mean(axis=1),
    }


def bout_deviation(recs, prep):
    """每个标签帧的姿态偏离 mean_pose 的程度 (归一化单位)。"""
    mean_pose = prep['mean_pose']
    out = []
    for r in recs:
        k = r['kps_lab']
        m = r['mask_lab']
        dev = np.linalg.norm(k - mean_pose[None], axis=-1)
        ok = m.any(axis=1)
        d = np.where(ok, dev.max(axis=1), np.nan)
        out.append(d)
    return np.concatenate(out)


print("=== 1. 逐帧特征与姿态偏离的相关性 (方案B, train 集) ===")
for source, pool in (("20fps", "none"), ("native", "none"), ("native", "mean")):
    recs = load_records(source=source, feature="mag")
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    # 标签轴上的姿态偏离 (20Hz, 两源相同)
    dev = bout_deviation(tr, prep)
    # CSI 侧逐帧特征, 也要在标签轴上取 (否则时间尺度不同)
    lts_all = []
    feats_all = []
    for r in tr:
        X = r['X']
        lts = r['label_ts']
        # 标签轴上每个点的 CSI 特征 = 最近邻采样
        j = np.clip(np.searchsorted(r['ts'], lts, side="right"), 1, len(r['ts']) - 1)
        pick = np.where(np.abs(lts - r['ts'][j]) <= np.abs(lts - r['ts'][j - 1]), j, j - 1)
        Xs = X[pick]
        f = frame_features(Xs)
        # 相邻标签点(0.05s)之间的帧差分能量
        d = np.abs(np.diff(Xs, axis=0)).mean(axis=1)
        lts_all.append(lts)
        feats_all.append((d, Xs.std(axis=1), Xs.mean(axis=1)))
    dev_all = dev
    fds = np.concatenate([f[0] for f in feats_all])
    sds = np.concatenate([f[1] for f in feats_all])
    mas = np.concatenate([f[2] for f in feats_all])
    n = min(len(dev_all), len(fds) - 1, len(sds), len(mas))
    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            return float('nan')
        return float(np.corrcoef(a[m], b[m])[0, 1])
    print("\n  源=%s (标签轴 20Hz 上统计, n=%d)" % (source, n))
    print("    frame_diff vs 姿态偏离  r = %+.4f" % corr(fds[:n], dev_all[:n]))
    print("    std_amp   vs 姿态偏离  r = %+.4f" % corr(sds[:n], dev_all[:n]))
    print("    mean_amp  vs 姿态偏离  r = %+.4f" % corr(mas[:n], dev_all[:n]))

print("\n\n=== 2. 帧间隔的物理含义 ===")
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    r = recs[0]
    dt = np.diff(r['ts'])
    print("  %-8s 帧间隔中位 %.2f ms | 标签轴间隔 50.00 ms -> 每个标签点跨 %.1f 个 CSI 帧"
          % (source, float(np.median(dt)) * 1e3,
             0.05 / float(np.median(dt))))

print("\n\n=== 3. 窗内可分性: 用 Fisher 判别比 (静止 vs 躺下) 复核交付包的说法 ===")
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    by = {}
    for r in recs:
        by.setdefault(r['action'], []).append(r)
    # 静止 vs 躺下
    stand = [r for r in by.get('stand', [])]
    lie = [r for r in by.get('lie', [])]
    if not stand or not lie:
        continue
    def feat_of(rs):
        out = []
        for r in rs:
            X = r['X']
            # 窗内统计特征: 每通道的均值/标准差/差分能量
            d = np.abs(np.diff(X, axis=0)).mean(axis=0)
            out.append(np.concatenate([X.mean(axis=0), X.std(axis=0), d]))
        return np.array(out)
    fs, fl = feat_of(stand), feat_of(lie)
    a, b = fs.mean(axis=0), fl.mean(axis=0)
    va, vb = fs.var(axis=0), fl.var(axis=0)
    fisher = (a - b) ** 2 / np.maximum(va + vb, 1e-9)
    print("  %-8s 静止vs躺下  Fisher top-20 均值 %.3f | top-1 %.3f | #>0.5 维度 %d"
          % (source, float(np.sort(fisher)[::-1][:20].mean()), float(fisher.max()),
             int((fisher > 0.5).sum())))

print("\n\n=== 4. 相位的可分性 (交付包称 20fps 下相位 Fisher 仅 0.44) ===")
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag_phase")
    by = {}
    for r in recs:
        by.setdefault(r['action'], []).append(r)
    stand, lie = by.get('stand', []), by.get('lie', [])
    if not stand or not lie:
        continue
    def feat_of(rs, off):
        out = []
        for r in rs:
            X = r['X'][:, off:]
            d = np.abs(np.diff(X, axis=0)).mean(axis=0)
            out.append(np.concatenate([X.mean(axis=0), X.std(axis=0), d]))
        return np.array(out)
    fs, fl = feat_of(stand, 192), feat_of(lie, 192)
    a, b = fs.mean(axis=0), fl.mean(axis=0)
    va, vb = fs.var(axis=0), fl.var(axis=0)
    fisher = (a - b) ** 2 / np.maximum(va + vb, 1e-9)
    print("  %-8s 相位 Fisher top-20 均值 %.3f | top-1 %.3f"
          % (source, float(np.sort(fisher)[::-1][:20].mean()), float(fisher.max())))
