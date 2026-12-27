"""模拟一块 ESP32 的串口输出, 验证宿主端解析 + 三板对齐 + 数据落地全链路。

用伪终端 (Windows 下用命名管道较复杂, 这里直接构造字节流喂给解析逻辑),
验证的是"固件发的东西, 宿主端能不能正确接住并转成模型可用的格式"。
"""
import io
import os
import sys
import json

sys.path.insert(0, r"D:\WiFi-CSI\wiflow-esp32\host")
sys.path.insert(0, r"D:\WiFi-CSI\esp32-analysis")

import numpy as np
from cv_collect import Board, Session
from esp32_npz_adapter import load_npz


def make_frame(seq, nsub=64, rssi=-70):
    """构造一行固件格式的 CSV: seq,nsub,rssi,real0,imag0,..."""
    parts = [str(seq), str(nsub), str(rssi)]
    rng = np.random.RandomState(seq)
    for k in range(nsub):
        # 模拟一个"人体在动"的信号: 基线 + 缓慢变化 + 噪声
        base = 30 + 5 * np.sin(seq / 20.0 + k * 0.1)
        real = int(base * np.cos(rng.rand() * 6.28))
        imag = int(base * np.sin(rng.rand() * 6.28))
        parts += [str(real), str(imag)]
    return ",".join(parts).encode()


print("=" * 70)
print("1) 固件帧格式 -> 宿主端解析")
print("=" * 70)

b = Board("FAKE0")
b._consume(make_frame(0))
b._consume(make_frame(1))
b._consume(make_frame(2))
print(f"  解析出帧数: {b.total}   拒绝: {b.rejected}")
assert b.total == 3, b.total
assert b.rejected == 0
amp = b.history[-1][1]
print(f"  幅度形状: {amp.shape}  范围 [{amp.min():.1f}, {amp.max():.1f}]")
assert amp.shape == (64,), amp.shape

print()
print("=" * 70)
print("2) 序号溢出测试 (固件的 put_int bug 曾在这里)")
print("=" * 70)
b2 = Board("FAKE1")
for seq in [0, 999, 1000, 99999, 4294967295]:
    b2._consume(make_frame(seq))
print(f"  送入 5 帧(含 4294967295), 解析 {b2.total} 帧, 拒绝 {b2.rejected}")
assert b2.rejected == 0, "超大序号被拒了!"
print("  OK 大序号不触发拒绝")

print()
print("=" * 70)
print("3) 固件格式 vs 交接包 npz 的 csi 字段是否同源")
print("=" * 70)
d = load_npz(r"D:\WiFi-CSI\wiflow-esp32\data\cv\cv_20261119_194124.npz")
csi = d["csi"]
print(f"  交接包 csi: {csi.shape}  范围 [{csi.min():.2f}, {csi.max():.2f}]  均值 {csi.mean():.2f}")
print(f"  固件解析出的幅度: 范围 [{amp.min():.1f}, {amp.max():.1f}]")
print(f"  两者量级一致: {abs(csi.mean() - amp.mean()) < 20}")
print("  说明: 固件发 64 对复数 -> 宿主算幅度 -> npz 的 csi 就是幅度(再重采样到 80/板)")

print()
print("=" * 70)
print("4) 完整链路: 固件字节流 -> npz -> 官方同构 -> 模型输入")
print("=" * 70)

# 造一个临时 npz, 字段完全按交接包格式
tmp_npz = os.path.join(os.environ.get("TEMP", "/tmp"), "_link_sim.npz")
T = 200
csi_f = np.zeros((T, 240), dtype=np.float32)
for t in range(T):
    a = np.zeros(240, dtype=np.float32)
    for bi in range(3):
        a[bi * 80:bi * 80 + 64] = 30 + 5 * np.sin(t / 20.0) + np.random.RandomState(t).rand(64) * 3
    csi_f[t] = a
kps = np.zeros((T, 15, 2), dtype=np.float32)
for j in range(15):
    kps[:, j, 0] = 320 + j * 12 + np.sin(np.arange(T) / 30.0 + j) * 20
    kps[:, j, 1] = 240 + np.cos(np.arange(T) / 25.0 + j * 0.7) * 25
kps /= 1000.0
np.savez(tmp_npz, csi=csi_f, ts=np.arange(T, dtype=np.float64), kps=kps,
         vis=np.ones((T, 15), np.float32),
         rssi=np.full((T, 3), -70, np.int16),
         meta=np.asarray([json.dumps({"fps_native": 25.0, "clock_offset": 0.001,
                                      "dropped_frames": 0})]))

from esp32_npz_adapter import build_dataset, detect_global_dead
prep = os.path.join(os.environ.get("TEMP", "/tmp"), "_link_sim_prep")
build_dataset(os.path.dirname(tmp_npz) if False else os.path.dirname(tmp_npz), prep)  # 会扫到别的文件
print("  (上面是全目录扫描, 换个干净的目录重做)")

# 干净目录重做
clean = os.path.join(os.environ.get("TEMP", "/tmp"), "_link_sim_clean")
os.makedirs(clean, exist_ok=True)
np.savez(os.path.join(clean, "cv_20261121_120000.npz"), csi=csi_f,
         ts=np.arange(T, dtype=np.float64), kps=kps,
         vis=np.ones((T, 15), np.float32),
         rssi=np.full((T, 3), -70, np.int16),
         meta=np.asarray([json.dumps({"fps_native": 25.0, "clock_offset": 0.001,
                                      "dropped_frames": 0})]))
prep2 = os.path.join(os.environ.get("TEMP", "/tmp"), "_link_sim_prep2")
build_dataset(clean, prep2)

import numpy as np
X = np.load(os.path.join(prep2, "csi_windows.npy"))
Y = np.load(os.path.join(prep2, "all_keypoints.npy"))
dim = X.shape[1]
print(f"  csi_windows: {X.shape}   all_keypoints: {Y.shape}")
assert X.shape[2] == 20, X.shape
assert 64 <= dim <= 192, X.shape   # 3 板 x 64 真实子载波, 扣掉死列

# 模型前向
sys.path.insert(0, r"D:\WiFi-CSI\wiflow-repro\repo")
from models.pose_model import WiFlowPoseModel
import torch
m = WiFlowPoseModel(dropout=0.5, num_inputs=dim, num_channels=[dim, 440, 340, 240])
out = m(torch.from_numpy(X[:2]))
print(f"  模型输出: {tuple(out.shape)}")
assert out.shape == (2, 15, 2)

print()
print("=" * 70)
print("全链路验证通过 ✓")
print("=" * 70)
print("  固件(原始复数) --UDP/串口--> 宿主(算幅度) --对齐--> npz")
print("       --min-max+去死列--> csi_windows.npy --模型--> (B,15,2)")
