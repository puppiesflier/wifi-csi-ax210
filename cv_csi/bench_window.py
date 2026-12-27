#!/usr/bin/env python3
"""探测: 不同窗口长度/降采样下, hybrid 模型单步训练耗时。"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from wiflow_ax210_hybrid import AX210HybridPoseModel

torch.set_num_threads(min(8, torch.get_num_threads()))
print("torch threads:", torch.get_num_threads())

model = AX210HybridPoseModel(dropout=0.3, time_mode="last")
rep = model.load_downstream_from_official()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
print("下游加载 %d 张量 | 参数量 %.2fM" % (rep["loaded"],
                                           sum(p.numel() for p in model.parameters()) / 1e6))

B = 32
for T in (40, 138, 275, 550):
    x = torch.randn(B, 192, T)
    y = torch.randn(B, 15, 2)
    m = torch.ones(B, 15)
    # warmup
    for _ in range(2):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    t0 = time.time()
    n = 5
    for _ in range(n):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    dt = (time.time() - t0) / n
    print("T=%4d  单步 %.3fs  |  每epoch(70步) %5.1fs  |  40epoch %6.1f min"
          % (T, dt, dt * 70, dt * 70 * 40 / 60))
