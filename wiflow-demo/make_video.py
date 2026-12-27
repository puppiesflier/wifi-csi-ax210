"""
用同学训练的权重生成姿态视频（真值 / 预测 / 左右对比）。

流程：
1. 从数据集中挑一个测试集文件的连续窗口段（默认 300 帧）
2. 用 wiflow-repro-kit 的权重推理
3. 生成 true_poses.mp4 / predicted_poses.mp4 / comparison_poses.mp4

用法: python make_video.py [--frames 300] [--fps 30] [--file-id -1]
"""
import argparse
import os
import sys

import numpy as np
import torch

# 使用打过补丁的纯净仓库
REPO = r"D:\WiFi-CSI\wiflow-repro\repo"
sys.path.insert(0, REPO)

KIT = r"D:\WiFi-CSI\wiflow-repro-kit"
DATA = r"d:\WiFi-CSI\archive\preprocessed_csi_data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300, help="视频帧数（连续窗口）")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--file-id", type=int, default=-1,
                    help="指定文件 id；-1 = 自动挑测试集中最长的连续段")
    ap.add_argument("--out-dir", default=os.path.join(KIT, "videos"))
    a = ap.parse_args()

    from models.pose_model import WiFlowPoseModel
    from visualization.pose_viz import create_side_by_side_video_opencv

    os.makedirs(a.out_dir, exist_ok=True)

    # ---- 找一段连续窗口 ----
    w2f = np.load(os.path.join(DATA, "window_info.npz"))["window_to_file"]
    n_files = int(w2f.max()) + 1

    if a.file_id >= 0:
        fid = a.file_id
    else:
        # 复现 evaluate.py 的 seed-42 文件级划分，从测试集里挑窗口最多的文件
        rng = np.random.RandomState(42)
        perm = rng.permutation(n_files)
        test_files = set(perm[int(n_files * 0.85):].tolist())
        counts = np.bincount(w2f, minlength=n_files)
        cand = [f for f in test_files if counts[f] >= a.frames]
        fid = max(cand, key=lambda f: counts[f])
        print(f"自动选择测试集文件 #{fid}（含 {counts[fid]} 个窗口）")

    win_idx = np.flatnonzero(w2f == fid)
    win_idx = win_idx[: a.frames]
    print(f"取文件 {fid} 的连续 {len(win_idx)} 帧")

    # ---- 读数据（与 evaluate.py 同口径：keypoint_scale=1000 像素坐标）----
    csi = np.load(os.path.join(DATA, "csi_windows.npy"), mmap_mode="r")
    kp = np.load(os.path.join(DATA, "all_keypoints.npy"), mmap_mode="r")
    X = np.asarray(csi[win_idx], dtype=np.float32)
    Y = np.asarray(kp[win_idx], dtype=np.float32) * 1000.0

    # ---- 加载同学权重 ----
    sd = torch.load(os.path.join(KIT, "best_pose_model.pth"), map_location="cpu")
    renames = {"att.": "attention.", "final_conv.": "decoder."}
    sd = {next((new + k[len(old):] for old, new in renames.items()
                if k.startswith(old)), k): v for k, v in sd.items()}
    model = WiFlowPoseModel(dropout=0.5)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print("权重加载成功（strict=True）")

    with torch.no_grad():
        P = torch.cat([model(torch.from_numpy(X[i:i + 64]))
                       for i in range(0, len(X), 64)]).numpy() * 1000.0

    # ---- 生成 3 个视频（keypoint_scale=1.0，因为已经是像素坐标）----
    create_side_by_side_video_opencv(
        Y, P, os.path.join(a.out_dir, "comparison_poses.mp4"),
        keypoint_scale=1.0, fps=a.fps)

    # train.py 补丁版动画函数（真值 + 预测各一个）
    from train import create_pose_animation_opencv
    create_pose_animation_opencv(
        Y, os.path.join(a.out_dir, "true_poses.mp4"),
        fps=a.fps, keypoint_scale=None)
    create_pose_animation_opencv(
        P, os.path.join(a.out_dir, "predicted_poses.mp4"),
        fps=a.fps, keypoint_scale=None)

    print(f"\n完成，输出目录: {a.out_dir}")
    for f in sorted(os.listdir(a.out_dir)):
        sz = os.path.getsize(os.path.join(a.out_dir, f)) / 1024
        print(f"  {f}  ({sz:.0f} KB)")


if __name__ == "__main__":
    main()
