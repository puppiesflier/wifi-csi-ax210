#!/usr/bin/env python3
"""核实: 各臂的"每帧代表的物理时间" 与 "每窗原始帧数"。

用户质疑: native 是原帧率, C1 却把它 pool='mean' 压成 40 帧, 每帧还是 50ms
-> 那跟 20fps 有什么区别? 确实, C1 不是"用原帧率", 只是"用高帧率数据做降噪"。

本脚本量化各臂:
  * 每窗原始帧数     (信息量的来源)
  * 降采样后每帧代表的物理时间
  * TCN 感受野覆盖的物理时间 (31 帧)
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing, SeqDataset

ARMS = [
    ("A",  "20fps", "mag", 40, "none"),
    ("B",  "20fps", "mag_phase", 40, "none"),
    ("C1", "native", "mag", 40, "mean"),
    ("C2", "native", "mag", 138, "none"),
    ("C3", "native", "mag", 548, "none"),   # 真正的原帧率 (2s x 275fps)
    ("D2", "native", "mag_phase", 138, "mean"),
    ("D3", "native", "mag_phase", 548, "none"),
]

print("%-4s %-8s %-10s %-6s %6s %10s %12s %12s %8s" % (
    "臂", "源", "特征", "pool", "frames", "窗内原始帧", "每帧物理时间",
    "感受野物理时间", "下游位置"))
print("-" * 110)

for name, source, feat, frames, pool in ARMS:
    recs = load_records(source=source, feature=feat)
    tr, _, _ = split_scheme_b(recs)
    prep = fit_preprocessing(tr)
    ds = SeqDataset(tr, prep, 2.0, 0.25, True, frames=frames, pool=pool)
    if not ds.samples:
        print("%-4s 无法构建" % name)
        continue
    raw_counts = []
    for ri, s, e, jl in ds.samples:
        raw_counts.append(e - s + 1)
    raw_counts = np.array(raw_counts)
    fps = recs[0]['fps']
    win_sec = 2.0
    per_frame_ms = win_sec * 1000.0 / frames
    # TCN 感受野: 4 层, kernel 3, dilation 1/2/4/8 -> 1+2+4+8=15 层感受野 = 31 帧
    rf_frames = 31
    rf_ms = rf_frames * per_frame_ms
    # 下游 4 次 stride-2 -> 时间轴位置数
    down_pos = max(1, frames // 16)
    print("%-4s %-8s %-10s %-6s %6d %10.0f %9.2f ms %11.2f ms %8d" % (
        name, source, feat, pool, frames, float(np.median(raw_counts)),
        per_frame_ms, rf_ms, down_pos))

print("""
说明:
  * "窗内原始帧" = 该窗口里实际有多少个原始 CSI 帧 (native 下是 548, 20fps 下是 40)
  * "每帧物理时间" = 降采样后, 模型每帧代表多少毫秒
  * "感受野物理时间" = TCN 31 帧覆盖的物理时长 -> 决定模型"看到"多少动态
  * "下游位置" = 4 次 stride-2 后时间轴剩多少位置 (官方 avg_pool 要 15)

结论: C1 每帧仍是 50ms, 感受野 1.55 秒, 与 A 完全一样 —— 只有"窗内原始帧数"
不同 (40 vs 548)。所以 C1 测的是**降噪收益**, 不是"用原帧率"。
C3 (548 帧) 才是真正的原帧率: 每帧 3.6ms, 感受野 112ms。
""")
