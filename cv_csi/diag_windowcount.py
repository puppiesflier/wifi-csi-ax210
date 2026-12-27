#!/usr/bin/env python3
"""对比两种切窗口径的样本量差异。

口径 1 (当前实现): 按**绝对时间**网格切窗
    stride = 0.25 秒, 两源起点集合一致
    -> 20fps: 356 窗口, native: 356 窗口  (完全相同)

口径 2 (原始实现): 按**帧数**算步长
    stride = stride_sec * fps, 各源按自己的帧率走
    -> 20fps: 356 窗口, native: ~4700 窗口  (13.5 倍)

关键问题: 到底是"窗内采样密度"有用, 还是"训练样本数"有用?
上面的诊断显示 frame_diff 与姿态偏离的相关只有 +0.08~+0.09,
说明 CSI 逐帧特征本身信息量弱 —— 那么**样本数**可能才是更重要的那个因子。
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    print("=" * 72)
    print("源=%s  记录 train %d / val %d / test %d" % (source, len(tr), len(va), len(te)))
    # 口径 1: 绝对时间
    for frames, pool in ((40, "mean"), (138, "none")):
        d = SeqDataset(tr, prep, 2.0, 0.25, True, frames=frames, pool=pool)
        print("  口径1(绝对时间) frames=%3d pool=%-4s -> train 窗口 %4d"
              % (frames, pool, len(d)))
    # 口径 2: 帧数步长 (原始实现) —— 手工模拟
    for frames, pool in ((40, "mean"), (138, "none")):
        n = 0
        for r in tr:
            w = max(4, int(round(2.0 * r['fps'])))
            st = max(1, int(round(0.25 * r['fps'])))
            ts = r['ts']
            for start in range(0, len(ts) - w + 1, st):
                end = start + w - 1
                if np.diff(ts[start:end + 1]).max() > 0.5:
                    continue
                n += 1
        print("  口径2(帧数步长) frames=%3d pool=%-4s -> train 窗口 %4d"
              % (frames, pool, n))

print("\n=== 每个训练样本含多少原始 CSI 帧 ===")
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    tr, _, _ = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    d = SeqDataset(tr, prep, 2.0, 0.25, True, frames=40, pool="mean")
    tot = 0
    for ri, s, e, jl in d.samples:
        tot += d.records[ri]['raw_csi'][s:e + 1].shape[0]
    print("  %-8s 窗口 %d, 原始 CSI 帧总量 %d (平均每窗 %.0f 帧)"
          % (source, len(d), tot, tot / len(d)))
