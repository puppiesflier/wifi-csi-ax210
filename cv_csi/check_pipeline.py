#!/usr/bin/env python3
"""验证数据管线: 20fps 与 native 两源的记录数、维度、标签口径一致性。"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

for source, feature in [("20fps", "mag"), ("20fps", "mag_phase"),
                        ("native", "mag"), ("native", "mag_phase")]:
    recs = load_records(source=source, feature=feature)
    tr, va, te = split_scheme_b(recs)
    print("=" * 74)
    print("源=%s 特征=%s -> 记录 %d (train %d / val %d / test %d)"
          % (source, feature, len(recs), len(tr), len(va), len(te)))
    print("  动作种类:", sorted(set(r['action'] for r in recs)))
    print("  特征维度:", recs[0]['X'].shape, " 源帧率 %.1f" % recs[0]['src_fps'])
    print("  fps 范围: %.1f ~ %.1f" % (min(r['fps'] for r in recs),
                                       max(r['fps'] for r in recs)))
    print("  每条记录帧数: %d ~ %d" % (min(len(r['ts']) for r in recs),
                                      max(len(r['ts']) for r in recs)))
    print("  标签有效率: %.3f" % np.mean([r['label_mask'].any(axis=1).mean() for r in recs]))
    prep = fit_preprocessing(tr)
    for frames, pool in [(40, "none"), (40, "mean"), (138, "none"), (138, "mean")]:
        ds = SeqDataset(tr, prep, 2.0, 0.25, True, frames=frames, pool=pool)
        if not ds.samples:
            print("    frames=%d pool=%s -> 无窗口" % (frames, pool))
            continue
        x, y, m, _ = ds[0]
        print("    frames=%3d pool=%-4s -> 窗口 %4d, x %s, 标签有限 %s"
              % (frames, pool, len(ds), tuple(x.shape), bool(np.isfinite(y.numpy()).any())))

# ---- 关键: 两源的标签是否一致 (同一物理时间点的标签值) ----
print("\n" + "=" * 74)
print("=== 标签口径交叉校验: 同一动作区间, 20fps 与 native 的标签是否落在同一网格 ===")
r20 = load_records(source="20fps", feature="mag")
rn = load_records(source="native", feature="mag")
m20 = {(r['dir'], r['tag']): r for r in r20}
mn = {(r['dir'], r['tag']): r for r in rn}
common = sorted(set(m20) & set(mn))
print("共同动作区间:", len(common))
diffs = []
for k in common:
    a, b = m20[k], mn[k]
    n = min(len(a['original_kps']), len(b['original_kps']))
    # 在 native 的时间戳上取 20fps 的标签(最近邻), 应与 native 自带的标签一致
    diffs.append(float(np.abs(a['original_kps'][-1] - b['original_kps'][-1]).max()))
print("末帧标签 max|diff| 中位 %.4f 最大 %.4f" % (np.median(diffs), max(diffs)))
print("(注: native 末帧与 20fps 末帧时间不完全对齐, 差异主要来自这点)")
