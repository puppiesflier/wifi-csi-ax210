#!/usr/bin/env python3
"""逐记录对比两源的窗口数, 找出差异来源。"""
import collections
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

r20 = load_records(source="20fps", feature="mag")
rn = load_records(source="native", feature="mag")
m20 = {(r['dir'], r['tag']): r for r in r20}
mn = {(r['dir'], r['tag']): r for r in rn}

print("=== 逐记录: 切窗统计差异 ===")
print("%-26s %6s %6s %8s %8s  %s" % ("记录", "n20", "nnat", "b20", "bnat", "说明"))
diffs = []
for k in sorted(set(m20) & set(mn)):
    a, b = m20[k], mn[k]
    # 各自算窗口数
    def nwin(r):
        ts = r['ts']; t0 = float(ts[0]); c = 0
        for i in range(int((ts[-1] - t0) // 0.25) + 1):
            x = t0 + i * 0.25; y = x + 2.0
            if y > float(ts[-1]):
                break
            i0 = int(np.searchsorted(ts, x, side="left"))
            i1 = int(np.searchsorted(ts, y, side="right")) - 1
            if i1 - i0 + 1 < 4:
                continue
            if np.diff(ts[i0:i1 + 1]).max() > 0.5:
                continue
            if not r['label_mask'][i1].any():
                continue
            ra, rb = float(x - t0), float(y - t0)
            if r['bouts'] and not any(p - .15 <= ra and rb <= q + .15 for p, q in r['bouts']):
                continue
            c += 1
        return c
    n1, n2 = nwin(a), nwin(b)
    if n1 != n2:
        nb1 = len(a['bouts']); nb2 = len(b['bouts'])
        diffs.append((k, n1, n2, nb1, nb2))
        print("%-26s %6d %6d %8d %8d  %s" % (
            "%s/%s" % k, n1, n2, nb1, nb2,
            "span差 %.3fs" % ((b['ts'][-1] - b['ts'][0]) - (a['ts'][-1] - a['ts'][0]))))
print("\n有差异的记录数: %d / %d" % (len(diffs), len(set(m20) & set(mn))))

print("\n=== 汇总 ===")
for src, recs in (("20fps", r20), ("native", rn)):
    tr, va, te = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    ds = SeqDataset(tr, prep, 2.0, 0.25, True, frames=40, pool="mean")
    dv = SeqDataset(va, prep, 2.0, 0.25, True, frames=40, pool="mean")
    dt = SeqDataset(te, prep, 2.0, 0.25, True, frames=40, pool="mean")
    print("%-8s train %4d / val %3d / test %3d  (bouts 为空的记录数 %d/%d)"
          % (src, len(ds), len(dv), len(dt),
             sum(1 for r in recs if not r['bouts']), len(recs)))
