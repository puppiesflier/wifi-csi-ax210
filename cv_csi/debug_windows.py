#!/usr/bin/env python3
"""定位两源窗口数差异的具体原因。"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset, MAX_GAP

for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag")
    tr, va, te = split_scheme_b(recs)
    r = tr[0]
    ts = r['ts']
    print("=" * 70)
    print("源=%s 记录 %s/%s  帧数 %d" % (source, r['dir'], r['tag'], len(ts)))
    print("  ts[0]=%.4f ts[-1]=%.4f span=%.4f s  fps=%.1f"
          % (ts[0], ts[-1], ts[-1] - ts[0], r['fps']))
    d = np.diff(ts)
    print("  帧间隔: 中位 %.4f s  最大 %.4f s  >0.5s 的个数 %d"
          % (np.median(d), d.max(), int((d > MAX_GAP).sum())))
    print("  bouts:", [(round(a, 2), round(b, 2)) for a, b in r['bouts']][:5])
    print("  label_mask[end].any() 比例 %.3f"
          % float(r['label_mask'].any(axis=1).mean()))

    # 手工复现切窗逻辑, 统计每一步过滤掉多少
    t0 = float(ts[0]); span = float(ts[-1] - t0)
    n_win = int(span // 0.25) + 1
    cnt = dict(total=0, short=0, gap=0, mask=0, bout=0, kept=0)
    for k in range(n_win):
        a = t0 + k * 0.25; b = a + 2.0
        if b > float(ts[-1]):
            break
        cnt['total'] += 1
        i0 = int(np.searchsorted(ts, a, side="left"))
        i1 = int(np.searchsorted(ts, b, side="right")) - 1
        if i1 - i0 + 1 < 4:
            cnt['short'] += 1; continue
        if np.diff(ts[i0:i1 + 1]).max() > MAX_GAP:
            cnt['gap'] += 1; continue
        if not r['label_mask'][i1].any():
            cnt['mask'] += 1; continue
        ra, rb = float(a - t0), float(b - t0)
        if not any(x - .15 <= ra and rb <= y + .15 for x, y in r['bouts']):
            cnt['bout'] += 1; continue
        cnt['kept'] += 1
    print("  切窗统计:", cnt)

    prep = fit_preprocessing(tr)
    ds = SeqDataset(tr, prep, 2.0, 0.25, True, frames=40, pool="mean")
    print("  SeqDataset 实际窗口数:", len(ds), " (手工 kept=%d)" % cnt['kept'])
