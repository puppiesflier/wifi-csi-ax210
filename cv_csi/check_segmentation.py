#!/usr/bin/env python3
"""验证: 动作划分是否真的生效, 以及切出来的段边界对不对。"""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import (load_records, split_scheme_b, _segments_for,
                        SINGLE_ACTIONS, SRC_20FPS)
import os
import glob
import os.path as osp

recs = load_records(source="20fps", feature="mag")
print("总记录数:", len(recs))
tags = Counter(r['tag'] for r in recs)
print("按段类型:", dict(tags))

# 期望: 单动作类 16 条 whole, 三动作类 24 目录 x 3 段 = 72 条
single = [r for r in recs if r['tag'] == 'whole']
seg = [r for r in recs if r['tag'].startswith('seg')]
print("whole 段: %d 条 (期望 16 = 6 个单动作目录 x 3 受试者, 扣掉 1front_walk2 缺标签)"
      % len(single))
print("seg 段:   %d 条 (期望 24 目录 x 3 段 = 72)" % len(seg))

# 目录 -> 段数 一致性
d = Counter(r['dir'] for r in recs)
per = {}
for r in recs:
    per.setdefault(r['dir'], []).append(r['tag'])
bad = {k: v for k, v in per.items()
       if len(v) != (1 if k[1:] in [a for a in SINGLE_ACTIONS] else 3)}
print("段数异常的目录:", bad if bad else "无")

print("\n=== 段边界核对 (以 2sit 为例) ===")
z = np.load(sorted(glob.glob(osp.join(SRC_20FPS, "2sit", "*.npz")))[0],
            allow_pickle=True)
ts = np.asarray(z["ts"], np.float64)
print("整段: %d 帧, ts[0]=%.3f ts[-1]=%.3f, 跨度 %.2fs" %
      (len(ts), ts[0], ts[-1], ts[-1] - ts[0]))
print("原始 20fps 末帧 = %.3f" % ts[-1])
for tag, t0, t1 in _segments_for("2sit"):
    n = int(((ts >= t0) & (ts <= t1)).sum())
    print("  %-6s 绝对区间 [%.3f, %.3f]  相对末帧 [%.1fs, %.1fs]  %d 帧 (%.2fs)"
          % (tag, t0, t1, ts[-1] - t0, ts[-1] - t1, n, t1 - t0))

print("\n=== 与旧 tata/ 划分对照 (同一 2sit 目录) ===")
old = np.load(r"D:\WiFi-CSI\cv_csi\tata\sit\2sit_1.npz", allow_pickle=True)
ots = np.asarray(old["ts"], np.float64)
print("tata/2sit_1.npz: %d 帧, ts[0]=%.3f ts[-1]=%.3f" % (len(ots), ots[0], ots[-1]))
new = [r for r in recs if r['dir'] == '2sit' and r['tag'] == 'seg1'][0]
print("新管线 2sit/seg1: %d 帧, ts[0]=%.3f ts[-1]=%.3f" %
      (len(new['ts']), new['ts'][0], new['ts'][-1]))
print("边界差: ts[0] %.4f s, ts[-1] %.4f s" %
      (new['ts'][0] - ots[0], new['ts'][-1] - ots[-1]))
print("csi 内容一致:", bool(np.array_equal(new['raw_csi'], np.asarray(old["csi"]))))

tr, va, te = split_scheme_b(recs)
print("\n划分后: train %d / val %d / test %d 条记录" % (len(tr), len(va), len(te)))
print("test 的动作分布:", dict(Counter(r['action'] for r in te)))
