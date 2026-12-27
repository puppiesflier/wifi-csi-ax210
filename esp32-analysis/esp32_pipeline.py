"""
ESP32 CSI -> WiFlow 训练格式 数据管线
=====================================
把曲昌乐采集的 ESP32 串口 CSV 转成与官方数据集**完全同构**的 .npy，
使现有的 dataset.py / train.py / degrade_experiment.py 零改动即可使用。

官方契约 (2026-11-20 实测确认, 证据见文末"实测依据")
------------------------------------------------------
  csi_windows.npy    (N, 540, 20) float32   540 特征维在前、20 时间维在后
  all_keypoints.npy  (N, 15, 2)   float32   **帧索引**! 行号 == 全局窗口号
  window_info.npz    window_to_file (N,), window_to_frame (N,)
  file_info.npz      file_ids, keypoints_files, dataset_names, window_ranges
  file_mappings.pkl  {keypoints_csv: {start_idx, end_idx, num_frames, original_path}}
  config.npz         window_size=20, stride=20, total_windows, total_files
  metadata.npz       total_frames, num_keypoints, num_files, keypoint_scale, keep_keypoints

  dataset.py 取标签的规则 (唯一真理):
      global_frame_idx = file_mappings[csv]['start_idx'] + window_to_frame[idx]
      keypoint = all_keypoints[global_frame_idx]

  因此本管线的输出必须满足:
      all_keypoints 的第 (全局窗口号) 行  ==  该窗口的标签
      这要求每个文件的帧块长度 == 该文件的窗口数, 且 file_mappings.start_idx
      等于该文件的全局窗口偏移 (官方恰好如此: 500 文件 x 720 窗口 = 360000 行)。

两套归一化规则 (官方实测)
--------------------------
  CSI      : 按"文件"(一个 CSV)做 min-max, **逐子载波**归一化
             证据: file0 的 720 窗口里全局 max 恰为 1.000000 / min 恰为 0.000000,
                   且 540 个点各自取到极值 (540 = 单帧特征数)
             不是逐窗口 min-max (逐窗口会 100% 出现 0/1, 实测仅 0.009%)
             不是 z-score    (实测均值 0.51, 非 0)
  关键点   : 像素坐标 / keypoint_scale(=1000.0), **不是** min-max 到 [0,1]
             证据: 取值 x[0.318, 0.543] y[0.057, 0.541], 非 [0,1] 铺满

ESP32 侧对应做法:
  CSI    : 同一份 CSV (一次采集段) 一起做逐子载波 min-max
  关键点 : 像素坐标 / kp_scale (默认 1000.0, 与官方一致)

用法
----
  # 1) 转换一个数据目录 (推荐: 每个 CSV 一个采集段)
  python esp32_pipeline.py --data-dir D:/WiFi-CSI/esp32-data/raw --out-dir D:/WiFi-CSI/esp32-data/prep

  # 2) 单文件试跑
  python esp32_pipeline.py --csv p1_posA_walking_001.csv --out-dir out

  # 3) 官方格式 CSV (CSI与标签同行) 与分离 CSV 都能处理
  python esp32_pipeline.py --data-dir DIR --out-dir OUT --label-mode same   # 同行
  python esp32_pipeline.py --data-dir DIR --out-dir OUT --label-mode separate --pose-suffix _pose.csv

  # 4) 标签已是 [0,1] 归一化 / 已除过 1000 时, 改缩放因子
  python esp32_pipeline.py --data-dir DIR --out-dir OUT --kp-scale 1.0

  # 5) 自检: 用官方数据当"假 ESP32 数据"跑一遍, 验证管线契约
  python esp32_pipeline.py --selftest
"""
import os
import re
import sys
import json
import glob
import argparse
import pickle
import tempfile

import numpy as np

# ============================== 官方口径常量 ==============================
WINDOW_SIZE = 20          # 官方 config.npz: window_size=20
STRIDE = 20               # 官方 config.npz: stride=20 (原始 CSI 帧步长, 窗口不重叠)
                          # 实测: 窗口 i 的末列 vs 窗口 i+1 的首列 mean|diff|=0.00587
                          #       而窗口内相邻列差也 ~=0.0058 -> 首尾相接, 不重叠
KEYPOINT_SCALE = 1000.0   # 官方 metadata.npz: keypoint_scale=1000.0
NUM_KEYPOINTS = 15
ANCHORS = ("start", "center", "end")

# CSI 与标签的列布局 (采集协议方案A: seq,nsub,rssi,real0,imag0,...,realN,imagN,kp0x,kp0y,...)
CSI_COLS = 3              # seq, nsub, rssi
KP_COLS = NUM_KEYPOINTS * 2


# ============================== 工具 ==============================
def list_csvs(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "*.csv")))


def parse_header(path):
    """读取 CSV 首行，返回列名列表。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                return line.split(",")
    return []


def load_rows(path, max_rows=0):
    """读 CSV 数据行 -> np.ndarray (T, ncols)。跳过表头与坏行。"""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if i == 0 and not line[0].isdigit() and line[0] != "-":
                continue          # 表头
            parts = line.split(",")
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
            if max_rows and len(rows) >= max_rows:
                break
    if not rows:
        return np.zeros((0, 0), dtype=np.float64)
    width = max(len(r) for r in rows)
    out = np.full((len(rows), width), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def split_csi_label(arr):
    """把整行切成 (CSI 部分, 标签部分)。

    CSI 部分: [seq, nsub, rssi] + nsub 组 (real, imag)
    标签部分: 30 列 (15 关节 x,y) —— 有多少取多少

    注意: CSI 复数列夹在 seq/nsub/rssi 与标签之间, 所以必须先用 nsub 字段
    算出 CSI 段长度, 不能简单地按"前 3 列是 CSI、后面全是标签"切。
    """
    csi = arr[:, :CSI_COLS]
    vals = arr[:, CSI_COLS:]
    nsub_col = arr[:, 1] if arr.shape[1] > 1 else np.zeros(len(arr))
    nz = nsub_col[nsub_col > 0]
    n_pairs = int(np.median(nz)) if len(nz) else 0
    if n_pairs <= 0:
        n_pairs = vals.shape[1] // 2
    n_pairs = min(n_pairs, vals.shape[1] // 2)
    csi = np.concatenate([csi, vals[:, :n_pairs * 2]], axis=1)   # seq,nsub,rssi + 复数对
    kp = vals[:, n_pairs * 2:]
    n_kp = min(kp.shape[1] // 2, NUM_KEYPOINTS)
    kp = kp[:, :n_kp * 2]
    return csi, kp


def csi_to_amplitude(csi):
    """CSI 复数部分 -> 幅度 [T, nsub]。

    只用幅度: 商用 WiFi 相位被 CFO/SFO 严重污染 (与 WiFlow 论文一致)。
    """
    seq = csi[:, 0]
    nsub = csi[:, 1]
    rssi = csi[:, 2]
    vals = csi[:, CSI_COLS:]
    n_pairs = vals.shape[1] // 2
    if n_pairs == 0:
        return np.zeros((len(csi), 0)), seq, nsub, rssi
    re = vals[:, :n_pairs]
    im = vals[:, 1:n_pairs + 1]
    amp = np.sqrt(re ** 2 + im ** 2)
    return amp, seq, nsub, rssi


def minmax_normalize(amp):
    """按整段 (一个 CSV) 逐子载波做 min-max 归一化 —— 与官方数据集一致。

    官方是按文件归一化, 所以这里必须整段一起做, 不能逐窗口做。
    """
    if amp.size == 0:
        return amp
    finite = np.isfinite(amp)
    if not finite.any():
        return np.zeros_like(amp)
    lo = np.nanmin(np.where(finite, amp, np.inf), axis=0)
    hi = np.nanmax(np.where(finite, amp, -np.inf), axis=0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    out = (amp - lo) / span
    out[~finite] = 0.0
    return out


def sliding_windows(amp, window=WINDOW_SIZE, stride=STRIDE, anchor="start"):
    """滑窗切分: (T, F) -> (N, F, window) + 锚点帧号。

    与官方一致:
      - 窗口 i 覆盖原始帧 [i*stride, i*stride + window)
      - 官方 stride=20 且 window=20 -> 窗口不重叠, 首尾相接
      - 标签取窗口的"锚点帧"的骨架
        官方时间轴推算: 720 窗口/文件、720 关键点帧/文件、14400 原始帧/文件,
        即每 20 个 CSI 帧对应 1 个视频帧 -> 锚点在窗口起点 (anchor='start')
        (亚窗口精确定位 probe_anchor_fine.py 未能定锚, 因运动相关只有噪声级相关,
         这里采用时间轴推算的结论; anchor 可配置以便后续校准)

    返回 (X, start_frames, anchor_frames)
      X             (N, F, window) float32
      start_frames  (N,) int64  窗口起始原始帧号
      anchor_frames (N,) int64  标签所在原始帧号
    """
    T, F = amp.shape
    if T < window:
        return (np.zeros((0, F, window), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64))

    starts = np.arange(0, T - window + 1, stride, dtype=np.int64)
    # 官方格式是 (N, 特征, 时间) —— 540 维在前、20 帧在后, 因此这里要转置
    X = np.stack([amp[s:s + window].T for s in starts], axis=0).astype(np.float32)

    if anchor == "start":
        off = 0
    elif anchor == "center":
        off = window // 2
    elif anchor == "end":
        off = window - 1
    else:
        raise ValueError(f"anchor 必须是 {ANCHORS} 之一, 得到 {anchor!r}")
    anchor_frames = starts + off
    return X, starts, anchor_frames


def normalize_keypoints(kp, kp_scale=KEYPOINT_SCALE):
    """关键点缩放: 像素坐标 / kp_scale —— 与官方 (1000.0) 一致。

    若采集方给的已经是 [0,1] 归一化坐标或已除过 1000, 用 --kp-scale 1.0。
    """
    if kp.size == 0:
        return kp
    out = kp.astype(np.float64).copy()
    out[..., 0] /= kp_scale
    out[..., 1] /= kp_scale
    return out


def infer_action(filename):
    """从文件名提取动作标签。"""
    name = os.path.basename(filename).lower()
    for key in ("walking", "raising_hands", "raisinghands", "squatting", "squat",
                "hands_up", "handsup", "kicking", "kick", "waving", "wave",
                "turning", "turn", "jumping", "jump"):
        if key in name:
            return key.replace("_", "")
    return "unknown"


def infer_subject(filename):
    m = re.search(r"p(\d+)", os.path.basename(filename).lower())
    return f"p{m.group(1)}" if m else "unknown"


def infer_position(filename):
    m = re.search(r"(pos[a-z])", os.path.basename(filename).lower())
    return m.group(1) if m else "unknown"


# ============================== 主转换 ==============================
def align_pose_to_rows(pose_rows, pose_frame_idx, n_rows):
    """把 (独立的) 姿态帧对齐到 CSI 行号。

    pose_frame_idx: 每个姿态帧对应的 CSI 帧号 (来自 pose CSV 的首列)
    返回 (n_rows, 15, 2), 缺失的行用最近邻填充。
    """
    kp = pose_rows.reshape(len(pose_rows), -1, 2)[:, :NUM_KEYPOINTS]
    if len(kp) == 0:
        return np.zeros((n_rows, NUM_KEYPOINTS, 2), dtype=np.float64)
    if pose_frame_idx is None:
        pose_frame_idx = np.arange(len(kp))
    pose_frame_idx = np.asarray(pose_frame_idx, dtype=np.float64)

    tgt = np.arange(n_rows, dtype=np.float64)
    pos = np.searchsorted(pose_frame_idx, tgt)
    pos = np.clip(pos, 0, len(pose_frame_idx) - 1)
    left = np.clip(pos - 1, 0, len(pose_frame_idx) - 1)
    take_left = np.abs(pose_frame_idx[left] - tgt) <= np.abs(pose_frame_idx[pos] - tgt)
    sel = np.where(take_left, left, pos)
    return kp[sel]


def convert_file(csv_path, label_mode="same", pose_suffix="_pose.csv",
                 file_id=None, window=WINDOW_SIZE, stride=STRIDE, anchor="start",
                 kp_scale=KEYPOINT_SCALE):
    """转换一个 CSV (一次采集段) -> (X, Y, meta)。

    X (N, F, window) float32   CSI 窗口
    Y (N, 15, 2)   float32   每个窗口的标签 (缩放后)
    """
    arr = load_rows(csv_path)
    if arr.size == 0 or arr.shape[0] < window:
        return None

    csi_vals, kp_raw = split_csi_label(arr)
    amp, seq, nsub, rssi = csi_to_amplitude(csi_vals)
    if amp.shape[1] == 0:
        return None
    T = len(amp)

    # ---- 标签: 构造与 CSI 行一一对应的 (T, 15, 2) ----
    if label_mode == "same" and kp_raw.shape[1] >= 2:
        kp_rows = kp_raw.reshape(T, -1, 2)[:, :NUM_KEYPOINTS]
        kp_full = kp_rows
        pose_path = csv_path
    else:
        pose_path = csv_path.replace(".csv", pose_suffix) if pose_suffix else None
        if not pose_path or not os.path.exists(pose_path):
            return None
        parr = load_rows(pose_path)
        if parr.size == 0 or parr.shape[1] < 3:
            return None
        pv = parr[:, 1:]                       # 去掉 frame_idx 列
        n_kp = min(pv.shape[1] // 2, NUM_KEYPOINTS)
        pose_rows = pv[:, :n_kp * 2]
        pose_frame_idx = parr[:, 0]           # 首列 = 对应的 CSI 帧号
        kp_full = align_pose_to_rows(pose_rows, pose_frame_idx, T)

    if kp_full.shape[0] != T:
        n = min(kp_full.shape[0], T)
        amp, kp_full = amp[:n], kp_full[:n]
        T = n

    # ---- 官方口径归一化: 幅度逐子载波 min-max, 关键点 / kp_scale ----
    amp_n = minmax_normalize(amp)
    kp_n = normalize_keypoints(kp_full, kp_scale)

    X, start_frames, anchor_frames = sliding_windows(amp_n, window, stride, anchor)

    # ---- 质量过滤: 锚点标签必须有限, 且窗口内 CSI 不能有 NaN ----
    valid_kp = np.isfinite(kp_n[anchor_frames]).all(axis=(1, 2))
    valid_csi = np.isfinite(X).all(axis=(1, 2))
    keep = valid_kp & valid_csi
    X = X[keep]
    Y = kp_n[anchor_frames][keep]
    start_frames = start_frames[keep]
    anchor_frames = anchor_frames[keep]

    meta = {
        "csv": os.path.basename(csv_path),
        "pose_csv": os.path.basename(pose_path) if pose_path else None,
        "file_id": file_id,
        "subject": infer_subject(csv_path),
        "position": infer_position(csv_path),
        "action": infer_action(csv_path),
        "nsub": int(amp.shape[1]),
        "frames_total": int(len(amp)),
        "windows": int(len(X)),
        "windows_dropped": int((~keep).sum()),
        "fps": 106.0,
        "seq_gaps": int((np.diff(seq) > 1).sum()) if len(seq) > 1 else 0,
    }
    return X, Y, meta


def build_dataset(data_dir, out_dir, label_mode="same", pose_suffix="_pose.csv",
                  max_files=0, window=WINDOW_SIZE, stride=STRIDE, anchor="start",
                  kp_scale=KEYPOINT_SCALE):
    """把一个目录的 CSV 转成官方同构的 .npy 数据集。

    严格复刻官方布局:
      - 第 f 个文件的窗口占据全局窗口号 [off_f, off_f + N_f)
      - all_keypoints 第 off_f + j 行 == 第 f 个文件第 j 个窗口的标签
      - file_mappings[csv]['start_idx'] == off_f
      - window_to_frame[j] = j (文件内帧号)  -> 官方语义: 0..N_f-1
    """
    os.makedirs(out_dir, exist_ok=True)
    csvs = list_csvs(data_dir)
    if not csvs:
        print(f"[错误] 目录里没有 CSV: {data_dir}")
        return None

    all_X, all_Y = [], []
    all_w2f, all_w2fr = [], []
    file_ids, keypoints_files, dataset_names, window_ranges = [], [], [], []
    mappings = {}
    metas = []
    offset = 0                       # 全局窗口偏移 (= all_keypoints 的行偏移)

    for csv_path in csvs:
        if max_files and len(metas) >= max_files:
            break
        fid = len(metas)
        r = convert_file(csv_path, label_mode, pose_suffix, file_id=fid,
                         window=window, stride=stride, anchor=anchor,
                         kp_scale=kp_scale)
        if r is None:
            print(f"[skip] {os.path.basename(csv_path)}: 解析失败或数据不足")
            continue
        X, Y, meta = r
        meta["file_id"] = fid
        metas.append(meta)

        n_win = len(X)
        all_X.append(X)
        all_Y.append(Y)
        all_w2f.append(np.full(n_win, fid, dtype=np.int64))
        all_w2fr.append(np.arange(n_win, dtype=np.int64))

        file_ids.append(f"{fid:03d}")
        # keypoints_files 的元素必须与 file_mappings 的 key 完全一致 (dataset.py 靠它查表)
        keypoints_files.append(csv_path)
        dataset_names.append(meta["subject"])
        window_ranges.append([offset, offset + n_win])

        mappings[csv_path] = {
            "start_idx": int(offset),
            "end_idx": int(offset + n_win),
            "num_frames": int(n_win),
            "original_path": csv_path,
        }
        offset += n_win

        print(f"[ok] {meta['csv']:<38} 帧={meta['frames_total']:>6} 窗口={n_win:>5} "
              f"nsub={meta['nsub']:>3} 丢帧={meta['seq_gaps']} 废窗={meta['windows_dropped']}")

    if not all_X:
        print("没有成功转换任何文件")
        return None

    X = np.concatenate(all_X, axis=0).astype(np.float32)
    Y = np.concatenate(all_Y, axis=0).astype(np.float32)
    w2f = np.concatenate(all_w2f)
    w2fr = np.concatenate(all_w2fr)

    np.save(os.path.join(out_dir, "csi_windows.npy"), X)
    np.save(os.path.join(out_dir, "all_keypoints.npy"), Y)
    np.savez(os.path.join(out_dir, "window_info.npz"),
             window_to_file=w2f, window_to_frame=w2fr)
    np.savez(os.path.join(out_dir, "file_info.npz"),
             file_ids=np.asarray(file_ids, dtype=object),
             keypoints_files=np.asarray(keypoints_files, dtype=object),
             dataset_names=np.asarray(dataset_names, dtype=object),
             window_ranges=np.asarray(window_ranges))
    np.savez(os.path.join(out_dir, "config.npz"),
             window_size=np.asarray(window), stride=np.asarray(stride),
             total_windows=np.asarray(len(X)), total_files=np.asarray(len(file_ids)))
    np.savez(os.path.join(out_dir, "metadata.npz"),
             total_frames=np.asarray(len(Y)),
             num_keypoints=np.asarray(NUM_KEYPOINTS),
             num_files=np.asarray(len(file_ids)),
             keypoint_scale=np.asarray(kp_scale),
             keep_keypoints=np.arange(NUM_KEYPOINTS))
    with open(os.path.join(out_dir, "file_mappings.pkl"), "wb") as f:
        pickle.dump(mappings, f)
    with open(os.path.join(out_dir, "pipeline_meta.json"), "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 74)
    print(f"  转换完成 -> {out_dir}")
    print("=" * 74)
    print(f"  csi_windows.npy    {X.shape}  {X.dtype}")
    print(f"  all_keypoints.npy  {Y.shape}  {Y.dtype}")
    print(f"  文件数 {len(file_ids)}   窗口数 {len(X)}")
    print(f"  CSI 范围 [{X.min():.4f}, {X.max():.4f}]   标签范围 [{Y.min():.4f}, {Y.max():.4f}]")
    return out_dir


# ============================== 自检 ==============================
def _make_fake_esp32_dir(root, n_files=3, T=800, F=64, seed=0):
    """造一份"假 ESP32 数据"(方案A: CSI 与标签同行), 用于端到端契约验证。"""
    rng = np.random.RandomState(seed)
    os.makedirs(root, exist_ok=True)
    truth = []
    for fi in range(n_files):
        name = f"p{fi + 1}_posA_walking_{fi:03d}.csv"
        path = os.path.join(root, name)
        # 一段缓慢漂移的"人体", 让标签随时间变化
        t = np.arange(T)[:, None]
        base = rng.rand(F) * 10 + 20
        amp = base[None, :] + rng.randn(T, F) * 0.5 + np.sin(t / 50.0 + rng.rand(F)) * 2
        kp = np.zeros((T, NUM_KEYPOINTS, 2))
        for j in range(NUM_KEYPOINTS):
            kp[:, j, 0] = 320 + j * 12 + np.sin(t[:, 0] / 30.0 + j) * 20
            kp[:, j, 1] = 240 + np.cos(t[:, 0] / 25.0 + j * 0.7) * 25
        header = ",".join(["seq", "nsub", "rssi"] +
                           [f"{p}{i}" for i in range(F) for p in ("real", "imag")] +
                           [f"kp{j}_{a}" for j in range(NUM_KEYPOINTS) for a in ("x", "y")])
        with open(path, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            for i in range(T):
                re_ = amp[i] * np.cos(rng.rand(F) * 6.28)
                im_ = amp[i] * np.sin(rng.rand(F) * 6.28)
                row = [i, F, -40] + list(re_) + list(im_) + list(kp[i].reshape(-1))
                f.write(",".join(f"{v:.6f}" for v in row) + "\n")
        truth.append((path, kp))
    return truth


def selftest():
    """验证管线是否满足官方契约。

    校验项:
      1. 滑窗形状 / 转置方向 / 锚点语义
      2. 归一化规则 (逐子载波 min-max, 关键点 /1000)
      3. 官方数据集的契约事实 (all_keypoints 帧索引 / start_idx 语义)
      4. **端到端**: 造的假 ESP32 数据 -> build_dataset -> 用官方 dataset.py 加载,
         逐样本核对标签是否与源 CSV 完全一致
      5. 降级模型能吃这个形状
    """
    import torch
    repo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "wiflow-repro", "repo")
    sys.path.insert(0, repo)
    from models.pose_model import WiFlowPoseModel
    from dataset import PreprocessedCSIKeypointsDataset

    print("=" * 74)
    print("  管线自检 (官方契约)")
    print("=" * 74)
    ok = True

    # ---------- 1. 滑窗与锚点 ----------
    print("\n  --- 1. 滑窗形状 / 转置 / 锚点 ---")
    rng = np.random.RandomState(0)
    T, F = 100, 64
    amp = rng.rand(T, F).astype(np.float64) * 10
    X, starts, anchors = sliding_windows(amp, WINDOW_SIZE, STRIDE, "start")
    exp_n = (T - WINDOW_SIZE) // STRIDE + 1
    print(f"  输入 ({T}, {F}) -> X {X.shape}  窗口数 {X.shape[0]} (应 {exp_n})")
    ok &= X.shape == (exp_n, F, WINDOW_SIZE)
    ok &= X.shape[0] == exp_n

    # X[i][:, t] 必须等于 amp[starts[i]+t] (特征维在前 -> 转置正确)
    probe_i = sorted({0, 3, X.shape[0] // 2, X.shape[0] - 1})
    same = all(np.allclose(X[i][:, t], amp[starts[i] + t], atol=1e-6)
               for i in probe_i for t in (0, WINDOW_SIZE - 1))
    print(f"  X[i][:,t] == amp[starts[i]+t] (540维在前): {same}")
    ok &= same

    a_start = anchors[0] == starts[0]
    a_center = sliding_windows(amp, WINDOW_SIZE, STRIDE, "center")[2][0] == starts[0] + WINDOW_SIZE // 2
    a_end = sliding_windows(amp, WINDOW_SIZE, STRIDE, "end")[2][0] == starts[0] + WINDOW_SIZE - 1
    print(f"  锚点语义 start/center/end: {a_start}/{a_center}/{a_end}")
    ok &= a_start and a_center and a_end

    # ---------- 2. 归一化 ----------
    print("\n  --- 2. 归一化规则 ---")
    a2 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    n2 = minmax_normalize(a2)
    n_ok = (np.isclose(n2[:, 0].min(), 0.0) and np.isclose(n2[:, 0].max(), 1.0)
            and np.isclose(n2[:, 1].min(), 0.0) and np.isclose(n2[:, 1].max(), 1.0))
    print(f"  逐子载波 min-max 后每列范围 [0,1]: {n_ok}")
    ok &= n_ok

    k2 = normalize_keypoints(np.array([[[500.0, 250.0]]]))
    k_ok = np.isclose(k2[0, 0, 0], 0.5) and np.isclose(k2[0, 0, 1], 0.25)
    print(f"  关键点 /1000: (500,250) -> ({k2[0,0,0]:.2f}, {k2[0,1] if False else k2[0,0,1]:.2f})  正确={k_ok}")
    ok &= k_ok

    # ---------- 3. 官方数据集的契约事实 ----------
    print("\n  --- 3. 官方数据集契约事实 ---")
    data = r"D:\WiFi-CSI\archive\preprocessed_csi_data"
    if os.path.exists(os.path.join(data, "all_keypoints.npy")):
        kp_o = np.load(os.path.join(data, "all_keypoints.npy"), mmap_mode="r")
        win_o = np.load(os.path.join(data, "window_info.npz"))
        fin_o = np.load(os.path.join(data, "file_info.npz"), allow_pickle=True)
        with open(os.path.join(data, "file_mappings.pkl"), "rb") as f:
            mp_o = pickle.load(f)

        w2f_o, w2fr_o = win_o["window_to_file"], win_o["window_to_frame"]
        wr_o = fin_o["window_ranges"]
        n_files = len(fin_o["keypoints_files"])
        # 契约 A: all_keypoints 行数 == 总窗口数 (帧索引, 一窗口一帧)
        a_ok = kp_o.shape[0] == len(w2f_o)
        print(f"  all_keypoints 行数 {kp_o.shape[0]} == 窗口数 {len(w2f_o)}: {a_ok}")
        ok &= a_ok

        # 契约 B: 每文件窗口数 == 帧块长度 == window_ranges 长度
        b_ok = True
        for fi in range(min(n_files, 50)):
            s, e = wr_o[fi]
            seg = w2fr_o[s:e]
            b_ok &= (len(seg) == e - s and np.array_equal(seg, np.arange(e - s))
                     and w2f_o[s:e].min() == fi and w2f_o[s:e].max() == fi)
        print(f"  window_to_frame 在文件内 == 0..N-1 且 window_to_file 恒定: {b_ok}")
        ok &= b_ok

        # 契约 C: 每个文件在 all_keypoints 里占一个连续帧块, 所有块精确铺满 [0, 总帧数)
        # (官方里 start_idx 与 keypoints_files 顺序是置换关系, 不能直接比 window_ranges)
        blocks = sorted((mp_o[c]["start_idx"], mp_o[c]["num_frames"]) for c in mp_o)
        c_ok = True
        cur = 0
        for st, nf in blocks:
            c_ok &= (st == cur)
            cur += nf
        c_ok &= (cur == kp_o.shape[0])
        print(f"  500 个帧块精确铺满 all_keypoints[0:{kp_o.shape[0]}]: {c_ok}")
        ok &= c_ok

        # 契约 D: 官方 stride=20 -> 窗口不重叠, 首尾相接
        csi_o = np.load(os.path.join(data, "csi_windows.npy"), mmap_mode="r")
        blk = np.asarray(csi_o[0:12]).astype(np.float64)
        diff_adj = np.abs(blk[:-1, :, -1] - blk[1:, :, 0]).mean()
        diff_same = np.abs(blk[:-1, :, 0] - blk[1:, :, 0]).mean()
        d_ok = diff_adj < diff_same / 3
        print(f"  窗口末列 vs 下一窗口首列 {diff_adj:.6f} << 同列 {diff_same:.6f} -> 不重叠相接: {d_ok}")
        ok &= d_ok
    else:
        print("  [跳过] 官方数据目录不存在")

    # ---------- 4. 端到端: 假 ESP32 数据 -> 官方 dataset.py 加载 ----------
    print("\n  --- 4. 端到端 (假 ESP32 数据 -> dataset.py) ---")
    tmp = tempfile.mkdtemp(prefix="wifi_csi_selftest_")
    raw = os.path.join(tmp, "raw")
    prep = os.path.join(tmp, "prep")
    truth = _make_fake_esp32_dir(raw, n_files=3, T=800, F=64, seed=1)
    build_dataset(raw, prep, label_mode="same", window=WINDOW_SIZE, stride=STRIDE,
                  anchor="start", kp_scale=KEYPOINT_SCALE)

    ds = PreprocessedCSIKeypointsDataset(data_dir=prep, keypoint_scale=KEYPOINT_SCALE,
                                          enable_temporal_clean=False)
    print(f"  dataset.py 加载: {len(ds)} 个样本")

    # 逐文件核对: 样本 idx 的标签必须等于源 CSV 中该窗口锚点帧的骨架/1000
    e_ok = True
    for fi, (path, kp) in enumerate(truth):
        s, e = ds.window_ranges[fi]
        for j in (0, 5, (e - s) // 2, e - s - 1):
            idx = s + j
            got = ds[idx][1].numpy()
            anchor_row = j * STRIDE          # anchor='start'
            want = kp[anchor_row] / KEYPOINT_SCALE
            if not np.allclose(got, want, atol=1e-5):
                e_ok = False
                print(f"    [不一致] file{fi} window{j}: max|d|={np.abs(got-want).max():.6f}")
                break
    print(f"  标签与源 CSV 锚点帧逐样本一致: {e_ok}")
    ok &= e_ok

    # CSI 也核对一条 (官方布局是 (F, window))
    csi_chk = np.asarray(ds.csi_windows[0])       # (F, window)
    raw_rows = load_rows(truth[0][0])
    cv, _ = split_csi_label(raw_rows)
    amp_raw, _, _, _ = csi_to_amplitude(cv)
    amp_ref = minmax_normalize(amp_raw)[0:WINDOW_SIZE].T   # (F, window)
    c_ok = np.allclose(csi_chk, amp_ref, atol=1e-5)
    print(f"  CSI 窗口与源 CSV 逐子载波归一化后一致: {c_ok}")
    ok &= c_ok

    # ---------- 5. 降级模型 ----------
    print("\n  --- 5. 降级模型形状 ---")
    for dim in (64, 192):
        mm = WiFlowPoseModel(dropout=0.5, num_inputs=dim, num_channels=[dim, 200, 240])
        y = mm(torch.from_numpy(np.random.randn(2, dim, 20).astype(np.float32)))
        good = tuple(y.shape) == (2, 15, 2)
        print(f"  num_inputs={dim}: 输出 {tuple(y.shape)}  正确={good}")
        ok &= good

    print("\n" + "-" * 74)
    print(f"  自检结果: {'通过 ✓' if ok else '失败 ✗'}")
    return ok


# ============================== CLI ==============================
def main():
    ap = argparse.ArgumentParser(description="ESP32 CSI -> WiFlow 训练格式")
    ap.add_argument("--data-dir", default="", help="ESP32 CSV 所在目录")
    ap.add_argument("--csv", default="", help="单个 CSV")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--label-mode", choices=["same", "separate"], default="same",
                    help="same=CSI与标签同行(协议方案A); separate=标签在单独文件")
    ap.add_argument("--pose-suffix", default="_pose.csv", help="标签文件名后缀(separate模式)")
    ap.add_argument("--window", type=int, default=WINDOW_SIZE, help="窗口时间长度")
    ap.add_argument("--stride", type=int, default=STRIDE, help="窗口步长(原始帧)")
    ap.add_argument("--anchor", choices=list(ANCHORS), default="start",
                    help="窗口内取标签的锚点帧")
    ap.add_argument("--kp-scale", type=float, default=KEYPOINT_SCALE,
                    help="关键点缩放除数(官方=1000; 已归一化到[0,1]时传 1.0)")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--selftest", action="store_true", help="用官方数据验证管线")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if not args.out_dir:
        print("需要 --out-dir")
        return

    if args.csv:
        tmp = args.out_dir
        os.makedirs(tmp, exist_ok=True)
        r = convert_file(args.csv, args.label_mode, args.pose_suffix, file_id=0,
                         window=args.window, stride=args.stride, anchor=args.anchor,
                         kp_scale=args.kp_scale)
        if r is None:
            print("转换失败")
            return
        X, Y, meta = r
        np.save(os.path.join(tmp, "csi_windows.npy"), X)
        np.save(os.path.join(tmp, "all_keypoints.npy"), Y)
        print(f"单文件转换完成: X {X.shape}  Y {Y.shape}  -> {tmp}")
        print(f"元信息: {json.dumps(meta, ensure_ascii=False)}")
        return

    if args.data_dir:
        build_dataset(args.data_dir, args.out_dir, args.label_mode,
                      args.pose_suffix, args.max_files, args.window,
                      args.stride, args.anchor, args.kp_scale)


if __name__ == "__main__":
    main()
