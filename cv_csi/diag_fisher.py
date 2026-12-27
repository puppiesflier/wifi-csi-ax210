#!/usr/bin/env python3
"""复核交付包的 Fisher 结论: "20->275fps 幅度可分性提升 2.6 倍"。

交付包给的数据:
    幅度 top-20 Fisher:  20fps = 3.31,  275fps = 8.76
我上一轮实测 (窗内聚合特征): 20fps = 13.23, 275fps = 12.31  (方向相反)

差异可能来自:
  (a) 特征口径: 交付包用**逐帧**特征, 我用**窗内聚合**特征
  (b) 样本数: native 的逐帧样本多 13.5 倍 -> 类内方差估计更稳 -> Fisher 虚高

(b) 是关键: Fisher = (mu1-mu2)^2 / (var1+var2)。类内方差是**均值**的
标准误的平方, 样本多 13.5 倍 -> 标准误小 sqrt(13.5)=3.7 倍 -> 分母小 13.5 倍
-> Fisher 天然大 13.5 倍。若不做样本量校正, 高帧率的 Fisher 是虚高的。

所以要用**无偏的类内方差** (ddof=1) 重算, 才公平。
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records

np.set_printoptions(precision=3, suppress=True)


def fisher_variants(fs, fl):
    """返回几种方差口径下的 Fisher。"""
    a, b = fs.mean(axis=0), fl.mean(axis=0)
    out = {}
    # (1) 朴素 (ddof=0): 分母是类内方差
    va0, vb0 = fs.var(axis=0), fl.var(axis=0)
    out['naive_ddof0'] = (a - b) ** 2 / np.maximum(va0 + vb0, 1e-9)
    # (2) 无偏 (ddof=1)
    va1, vb1 = fs.var(axis=0, ddof=1), fl.var(axis=0, ddof=1)
    out['unbiased_ddof1'] = (a - b) ** 2 / np.maximum(va1 + vb1, 1e-9)
    # (3) Cohen's d: 标准化均值差 (与样本量无关)
    pooled = np.sqrt((va1 + vb1) / 2)
    out['cohens_d'] = (a - b) / np.maximum(pooled, 1e-9)
    return out


for feat_name, feat in (("幅度", "mag"), ("幅度+相位", "mag_phase")):
    print("=" * 76)
    print("特征: %s" % feat_name)
    for source in ("20fps", "native"):
        recs = load_records(source=source, feature=feat)
        by = {}
        for r in recs:
            by.setdefault(r['action'], []).append(r)
        stand, lie = by.get('stand', []), by.get('lie', [])
        if not stand or not lie:
            continue

        # (A) 逐帧特征 (交付包口径的可能性之一)
        rows_s, rows_l = [], []
        for r in stand:
            X = r['X']
            d = np.abs(np.diff(X, axis=0)).mean(axis=0)
            rows_s.append(np.concatenate([X.mean(axis=0), X.std(axis=0), d]))
        for r in lie:
            X = r['X']
            d = np.abs(np.diff(X, axis=0)).mean(axis=0)
            rows_l.append(np.concatenate([X.mean(axis=0), X.std(axis=0), d]))
        fs, fl = np.array(rows_s), np.array(rows_l)

        # (B) 逐帧样本 (每个 CSI 帧一个样本)
        frame_s = np.concatenate([r['X'] for r in stand])
        frame_l = np.concatenate([r['X'] for r in lie])

        print("\n  源=%s" % source)
        for tag, A, B in (("窗内聚合", fs, fl), ("逐帧样本", frame_s, frame_l)):
            fv = fisher_variants(A, B)
            print("    %-8s n_stand=%5d n_lie=%5d" % (tag, len(A), len(B)))
            for k, v in fv.items():
                srt = np.sort(v)[::-1]
                print("       %-16s top-20均值 %8.3f  top-1 %8.3f  #>0.5 %d"
                      % (k, srt[:20].mean(), srt[0], int((v > 0.5).sum())))
    print()
