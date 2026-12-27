"""验证官方标签索引契约 (决定 ESP32 管线输出什么格式)。

检验 1: all_keypoints 的排布顺序
       - A) 按 file_info.keypoints_files 顺序 (file0='094_', start_idx=66960)
       - B) 按 file_mappings.start_idx 顺序 (file0='001_', start_idx=0)
       用 "块内平滑 / 块边界跳变" 判别:
       若 all_keypoints 按某顺序排布, 则每 720 行为一个文件,
       正确顺序下块内位移平滑、块边界有跳变; 错误顺序下块内也是乱的。

检验 2: dataset.py 的查找规则是否正确
       global_frame_idx = mapping['start_idx'] + window_to_frame
       用训练好的权重在官方数据上跑一遍, 看 PCK@20 是否接近已知的 96.23%。
       若规则用错, PCK 会掉到接近随机。
"""
import os
import pickle
import numpy as np
import torch

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"
REPO = r"D:\WiFi-CSI\wiflow-repro\repo"
import sys
sys.path.insert(0, REPO)

kp = np.load(os.path.join(D, "all_keypoints.npy"), mmap_mode="r")
csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
finfo = np.load(os.path.join(D, "file_info.npz"), allow_pickle=True)
mp = pickle.load(open(os.path.join(D, "file_mappings.pkl"), "rb"))
kf = list(finfo["keypoints_files"])

K = np.asarray(kp[:720 * 20])          # 前 20 个文件
disp = np.linalg.norm(np.diff(K, axis=0), axis=2).mean(axis=1)   # 帧间位移

print("--- 检验 1: all_keypoints 排布顺序 ---")
print(f"  行 0..719  内部位移: 均值={disp[:719].mean():.5f}")
print(f"  行 720 边界位移:      {disp[719]:.5f}")
print(f"  行 1440 边界位移:     {disp[1439]:.5f}")
interior = np.concatenate([disp[i * 720:(i + 1) * 720 - 1] for i in range(20)])
bounds = np.array([disp[i * 720 - 1] for i in range(1, 20)])
print(f"  块内位移均值 = {interior.mean():.5f}   块边界位移均值 = {bounds.mean():.5f}")
ratio = bounds.mean() / max(interior.mean(), 1e-9)
print(f"  边界/块内 = {ratio:.2f}   (>1.5 说明这是文件边界 -> 排布正确)")
print(f"  file_info 顺序: 首文件 {kf[0]} (start_idx={mp[kf[0]]['start_idx']})")
first_by_start = sorted(kf, key=lambda k: mp[k]["start_idx"])[0]
print(f"  start_idx 顺序: 首文件 {first_by_start} (start_idx={mp[first_by_start]['start_idx']})")

print("\n--- 检验 2: dataset.py 查找规则 + 训练好的权重 ---")
from models.pose_model import WiFlowPoseModel

model = WiFlowPoseModel(dropout=0.5)
sd = torch.load(os.path.join(REPO, "best_pose_model_trained.pth"), map_location="cpu")
sd = {(k.replace("att.", "attention.", 1) if k.startswith("att.") else
       k.replace("final_conv.", "decoder.", 1) if k.startswith("final_conv.") else k): v
      for k, v in sd.items()}
model.load_state_dict(sd, strict=True)
model.eval()

w2f = win["window_to_file"]
w2fr = win["window_to_frame"]

rng = np.random.default_rng(0)
sel = rng.choice(len(csi), size=3000, replace=False)
sel.sort()
X = np.asarray(csi[sel], dtype=np.float32)

Y_rule = np.empty((len(sel), 15, 2), dtype=np.float32)
Y_direct = np.asarray(kp[sel], dtype=np.float32)     # 直接同索引取 (窗口索引)
for n, idx in enumerate(sel):
    fi = w2f[idx]
    csv_file = kf[fi]
    gi = mp[csv_file]["start_idx"] + w2fr[idx]
    if gi < len(kp):
        Y_rule[n] = kp[gi]

with torch.no_grad():
    P = model(torch.from_numpy(X)).numpy()


def ev(p, y, tag):
    d = np.linalg.norm(p - y, axis=2)
    print(f"  {tag:<34} MPJPE={d.mean():.4f}  PCK@20={(d < 0.2).mean() * 100:6.2f}%")


print(f"  规则标签 start_idx+frame 归一化范围: [{Y_rule.min():.3f}, {Y_rule.max():.3f}]")
print(f"  直接同索引标签     归一化范围: [{Y_direct.min():.3f}, {Y_direct.max():.3f}]")
ev(P, Y_rule, "标签 = start_idx + frame_idx")
ev(P, Y_direct, "标签 = all_keypoints[窗口索引]")
