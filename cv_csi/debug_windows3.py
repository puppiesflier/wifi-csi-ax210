#!/usr/bin/env python3
"""检查 train/val 划分后窗口数差异 (277 vs 283) 的来源。"""
import collections
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

r20 = load_records(source="20fps", feature="mag")
rn = load_records(source="native", feature="mag")
tr20, va20, te20 = split_scheme_b(r20)
trn, van, ten = split_scheme_b(rn)

m20 = {(r['dir'], r['tag']): r for r in r20}
mn = {(r['dir'], r['tag']): r for r in rn}
print("20fps  train %d val %d test %d" % (len(tr20), len(va20), len(te20)))
print("native train %d val %d test %d" % (len(trn), len(van), len(ten)))
print("划分出的文件集合是否相同:",
      set(r['file'] for r in tr20) == set(r['file'] for r in trn),
      set(r['file'] for r in va20) == set(r['file'] for r in van),
      set(r['file'] for r in te20) == set(r['file'] for r in ten))

# 逐记录比对每个 split 的窗口数
prep20 = fit_preprocessing(tr20)
prepn = fit_preprocessing(trn)


def per_rec(recs, prep):
    d = collections.Counter()
    for r in recs:
        ds = SeqDataset([r], prep, 2.0, 0.25, True, frames=40, pool="mean")
        d[(r['dir'], r['tag'])] = len(ds)
    return d


for name, a, b, pa, pb in (("train", tr20, trn, prep20, prepn),
                           ("val", va20, van, prep20, prepn),
                           ("test", te20, ten, prep20, prepn)):
    da = per_rec(a, pa)
    db = per_rec(b, pb)
    diff = [(k, da[k], db[k]) for k in sorted(set(da) & set(db)) if da[k] != db[k]]
    print("\n%s: 记录 %d, 差异 %d" % (name, len(da), len(diff)))
    for k, x, y in diff[:12]:
        ra = m20.get(k); rb = mn.get(k)
        print("   %-26s 20fps=%3d native=%3d | bouts20=%s boutsnat=%s"
              % ("%s/%s" % k, x, y,
                 [(round(p, 2), round(q, 2)) for p, q in (ra['bouts'] if ra else [])][:3],
                 [(round(p, 2), round(q, 2)) for p, q in (rb['bouts'] if rb else [])][:3]))
