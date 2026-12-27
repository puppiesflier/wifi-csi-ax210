#!/usr/bin/env python3
"""最终校验: 两源的窗口集合是否完全一致 (逐样本对比)。"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

res = {}
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    kw = dict(frames=40, pool="mean")
    ds_tr = SeqDataset(tr, prep, 2.0, 0.25, True, **kw)
    ds_va = SeqDataset(va, prep, 2.0, 0.25, True, **kw)
    ds_te = SeqDataset(te, prep, 2.0, 0.25, True, **kw)
    res[source] = dict(tr=ds_tr, va=ds_va, te=ds_te,
                       recs={r['file'] + '_' + r['tag']: r for r in recs})

for split in ("tr", "va", "te"):
    a, b = res["20fps"][split], res["native"][split]
    ka = [(s[0], s[3]) for s in a.samples]
    kb = [(s[0], s[3]) for s in b.samples]
    same = ka == kb
    print("%s: 20fps %3d / native %3d  样本序列完全一致: %s"
          % (split, len(ka), len(kb), same))
    if not same:
        only_a = [x for x in ka if x not in set(kb)]
        only_b = [x for x in kb if x not in set(ka)]
        print("   仅 20fps 有:", only_a[:8])
        print("   仅 native 有:", only_b[:8])

# 标签也必须一致
a, b = res["20fps"]["te"], res["native"]["te"]
ya, ma = a.labels(); yb, mb = b.labels()
print("\ntest 标签完全一致: %s  max|diff|=%.2e" %
      (np.array_equal(ya, yb), float(np.abs(ya - yb).max())))
print("test mask 完全一致: %s" % np.array_equal(ma, mb))

# 窗口内的物理时长一致吗
print("\n=== 窗口物理覆盖时长 ===")
for source in ("20fps", "native"):
    ds = res[source]["tr"]
    d = []
    for ri, s, e, jl in ds.samples[:200]:
        r = ds.records[ri]
        d.append(r['ts'][e] - r['ts'][s])
    d = np.array(d)
    print("  %-8s 窗内跨度: 中位 %.3f s  帧数中位 %d"
          % (source, float(np.median(d)),
             int(np.median([ds.records[ri]['ts'][e] - ds.records[ri]['ts'][s] + 1
                            for ri, s, e, _ in ds.samples[:200]]))))

# 每一帧代表的物理时间
print("\n=== 每帧物理间隔 ===")
for source in ("20fps", "native"):
    ds = res[source]["tr"]
    spans, ns = [], []
    for ri, s, e, jl in ds.samples[:200]:
        r = ds.records[ri]
        spans.append(r['ts'][e] - r['ts'][s])
        ns.append(e - s + 1)
    print("  %-8s 窗内跨度中位 %.3f s | 窗内帧数中位 %d | 原始帧间隔 %.2f ms | "
          "降到 40 帧后每帧代表 %.2f ms"
          % (source, float(np.median(spans)), int(np.median(ns)),
             1000.0 / res[source]["tr"].records[ds.samples[0][0]]['fps'],
             2000.0 / 40))
