#!/usr/bin/env python3
"""汇总 A 臂多种子结果, 给出 test 集上的统计噪声。

要回答: A(0.3006) / C1(0.2844) / C2(0.2024) 之间的差异, 是真实效应
还是随机波动?

判据: 若 test PCK 的种子间标准差 sigma 远大于臂间差异, 则这些差异
没有统计意义, 不能用来支持任何"帧率有效/无效"的结论。
"""
import glob
import json
import os.path as osp

import numpy as np

ROOT = r"D:\WiFi-CSI\results"

ARMS = {
    'A':  ('20fps/幅度/40帧/抽样',  'wiflow_armA'),
    'C1': ('native/幅度/40帧/平均',   'wiflow_armC1'),
    'C2': ('native/幅度/138帧/抽样',  'wiflow_armC2'),
}

print("=" * 96)
print("A 臂多种子: test 集上的统计噪声")
print("=" * 96)

rows = []
for d in sorted(glob.glob(osp.join(ROOT, "wiflow_armA*"))):
    f = osp.join(d, "metrics.json")
    if not osp.exists(f):
        continue
    m = json.load(open(f, encoding="utf-8"))
    rows.append((m.get('seed', 42), d, m))

if len(rows) < 2:
    print("种子数不足 (当前 %d), 至少需要 2 个" % len(rows))
else:
    print("%-6s %-10s %-10s %-10s %-10s %-10s %-10s" % (
        "seed", "test", "val", "静态基线", "配对打乱", "Δ静态", "Δ打乱"))
    print("-" * 96)
    for seed, d, m in rows:
        print("%-6d %-10.4f %-10.4f %-10.4f %-10.4f %-10.4f %-10.4f" % (
            seed, m['test_real_csi']['pck20'], m['val_pck20'],
            m['test_static_baseline']['pck20'], m['test_paired_shuffle']['pck20'],
            m['gain_vs_static'], m['gain_vs_paired']))

    def stat(key):
        v = np.array([m[key] for _s, _d, m in rows], np.float64)
        return v.mean(), v.std(ddof=1), v.min(), v.max()

    print("\n" + "=" * 96)
    print("统计量 (n=%d 个种子)" % len(rows))
    print("=" * 96)
    print("%-22s %10s %10s %10s %10s" % ("指标", "均值", "标准差", "最小", "最大"))
    print("-" * 66)
    for label, key in (("test PCK@20", 'test_real_csi'),
                       ("test MPJPE", 'test_real_csi')):
        pass
    tp = np.array([m['test_real_csi']['pck20'] for _s, _d, m in rows])
    mp = np.array([m['test_real_csi']['mpjpe'] for _s, _d, m in rows])
    va = np.array([m['val_pck20'] for _s, _d, m in rows])
    st = np.array([m['test_static_baseline']['pck20'] for _s, _d, m in rows])
    sh = np.array([m['test_paired_shuffle']['pck20'] for _s, _d, m in rows])
    for label, v in (("test PCK@20", tp), ("test MPJPE", mp),
                     ("val PCK@20", va), ("静态基线 PCK", st),
                     ("配对打乱 PCK", sh)):
        print("%-22s %10.4f %10.4f %10.4f %10.4f" % (
            label, v.mean(), v.std(ddof=1), v.min(), v.max()))

    sigma = tp.std(ddof=1)
    print("\n" + "=" * 96)
    print("与其它臂的比较 (A 的种子间标准差 = %.4f)" % sigma)
    print("=" * 96)
    print("%-34s %10s %10s %12s" % ("臂", "test", "Δ vs A", "是否在 1σ 内"))
    print("-" * 70)
    base = tp.mean()
    for arm, (desc, dirname) in ARMS.items():
        f = osp.join(ROOT, dirname, "metrics.json")
        if not osp.exists(f):
            continue
        m = json.load(open(f, encoding="utf-8"))
        v = m['test_real_csi']['pck20']
        diff = v - base
        if arm == 'A':
            print("%-34s %10.4f %10s %12s" % ("%s (%s)" % (arm, desc), v, "-", "-"))
        else:
            in1 = abs(diff) <= sigma
            print("%-34s %10.4f %+10.4f %12s" % (
                "%s (%s)" % (arm, desc), v, diff,
                "是(无统计意义)" if in1 else "否(可能有意义)"))

    print("\n结论:")
    if sigma > 0.05:
        print("  种子间标准差 %.4f 偏大 —— test 集只有受试者3 的 27 条记录 / 182 窗口," % sigma)
        print("  逐动作切开后有的动作只剩 2 个窗口 (抬双手)。这个规模下 test PCK 的")
        print("  波动主要来自小样本, **A/C1/C2 之间的差异不足以支撑结论**。")
    else:
        print("  种子间标准差 %.4f, 相对较小。" % sigma)
    print("\n  建议: 主指标改用 **val + 配对打乱 Δ** 或 **多受试者 CV**, ")
    print("  而不是单个受试者的 test PCK。")
