#!/usr/bin/env python3
"""汇总各臂结果, 生成对照表。"""
import glob
import json
import os
import os.path as osp

import numpy as np

ROOT = r"D:\WiFi-CSI\results"
ARM_DESC = {
    'A':  '20fps / 幅度 / 40帧 / 抽样   (基线)',
    'B':  '20fps / 幅度+相位 / 40帧 / 抽样',
    'C1': 'native / 幅度 / 40帧 / 分桶平均',
    'C2': 'native / 幅度 / 138帧 / 抽样',
    'D1': 'native / 幅度+相位 / 40帧 / 分桶平均',
    'D2': 'native / 幅度+相位 / 138帧 / 分桶平均',
}
ORDER = ['A', 'B', 'C1', 'C2', 'D1', 'D2']

rows = []
for arm in ORDER:
    d = osp.join(ROOT, "wiflow_arm" + arm)
    f = osp.join(d, "metrics.json")
    if not osp.exists(f):
        continue
    m = json.load(open(f, encoding="utf-8"))
    rows.append((arm, m))

if not rows:
    print("没有找到任何臂的结果")
    raise SystemExit

print("=" * 108)
print("AX210 A/B/C/D 对照汇总   (方案B: train=受试者1+2, test=受试者3)")
print("=" * 108)
print("%-4s %-42s %8s %8s %8s %8s %8s" %
      ("臂", "配置", "test", "静态基线", "配对打乱", "Δ静态", "Δ打乱"))
print("-" * 108)
for arm, m in rows:
    cfg = m['arm_cfg']
    desc = "%s/%s/%d帧/%s" % (cfg['source'], 'mag+pha' if 'phase' in cfg['feature'] else '幅度',
                               cfg['frames'], '平均' if cfg['pool'] == 'mean' else '抽样')
    print("%-4s %-42s %8.4f %8.4f %8.4f %+8.4f %+8.4f" % (
        arm, desc, m['test_real_csi']['pck20'], m['test_static_baseline']['pck20'],
        m['test_paired_shuffle']['pck20'], m['gain_vs_static'], m['gain_vs_paired']))

print("\n门槛:")
print("%-4s %-12s %-12s %-12s %-12s" % ("臂", "A(>mean_pose)", "B(>静态)", "B2(>打乱)", "离散度"))
print("-" * 60)
for arm, m in rows:
    print("%-4s %-12s %-12s %-12s %-12.3f" % (
        arm,
        "PASS" if m['gate_A_beat_mean_pose'] else "FAIL",
        "PASS" if m['gate_B_beat_static'] else "FAIL",
        "PASS" if m['gate_B2_beat_paired'] else "FAIL",
        m['dispersion_ratio']))

if len(rows) >= 2:
    a = [m for arm, m in rows if arm == 'A']
    c1 = [m for arm, m in rows if arm == 'C1']
    if a and c1:
        da, dc = a[0], c1[0]
        print("\n=== A vs C1 (唯一变量: 窗内降噪, 548 帧 -> 40 桶平均) ===")
        print("  test PCK@20   %.4f -> %.4f   (%+.4f)" % (
            da['test_real_csi']['pck20'], dc['test_real_csi']['pck20'],
            dc['test_real_csi']['pck20'] - da['test_real_csi']['pck20']))
        print("  MPJPE         %.4f -> %.4f   (%+.4f)" % (
            da['test_real_csi']['mpjpe'], dc['test_real_csi']['mpjpe'],
            dc['test_real_csi']['mpjpe'] - da['test_real_csi']['mpjpe']))
        print("  Δ静态          %+.4f -> %+.4f" % (
            da['gain_vs_static'], dc['gain_vs_static']))
        print("  Δ配对打乱      %+.4f -> %+.4f" % (
            da['gain_vs_paired'], dc['gain_vs_paired']))
        print("  离散度比       %.3f -> %.3f" % (
            da['dispersion_ratio'], dc['dispersion_ratio']))

        print("\n  逐动作 PCK@20:")
        acts = sorted(set(list(da['test_by_action'].keys()) +
                          list(dc['test_by_action'].keys())))
        print("    %-12s %10s %10s %10s" % ("动作", "A", "C1", "Δ"))
        for act in acts:
            va = da['test_by_action'].get(act, {}).get('pck20')
            vc = dc['test_by_action'].get(act, {}).get('pck20')
            if va is None or vc is None:
                continue
            print("    %-12s %10.4f %10.4f %+10.4f" % (act, va, vc, vc - va))

# 汇总表
out = {arm: m for arm, m in rows}
with open(osp.join(ROOT, "arm_comparison.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n汇总 -> %s" % osp.join(ROOT, "arm_comparison.json"))
