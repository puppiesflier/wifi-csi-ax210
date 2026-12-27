"""
npz -> 官方同构 .npy 适配器
============================
把曲昌乐交接包 `cv_collect.py` 产出的 npz 转成与官方数据集**完全同构**的 npy，
使 `dataset.py` / `train.py` / `train_esp32.py` 零改动即可消费。

与 esp32_pipeline.py (CSV 路线) 的关系
--------------------------------------
两条路线产出**同一套文件格式**，下游完全一致:

    CSV  (esp32_pipeline.py)  ──┐
                                  ├──> csi_windows.npy + all_keypoints.npy + ...
    npz  (esp32_npz_adapter.py)─┘

npz 侧的特点 (交接包 cv_collect.py)
-----------------------------------
  csi   (N, 240) float32   3 板 × 64 子载波, 各 tile 重采样到 80 后拼接
  ts    (N,)      float64  主机接收时间
  kps   (N, 15, 2) float32 姿态, **已插值到每个 CSI 时间戳** (时间对齐已完成)
  vis   (N, 15)   float32 逐点可见度, 0 = 摄像头没看到
  rssi  (N, 3)    int16   每板 RSSI (老数据全 0, 早期 bug)
  meta  JSON 串            标定系数 / 帧率 / 时钟偏移

必须做的三处修正 (与官方口径对齐)
---------------------------------
1. **归一化**: npz 里是原始幅度 (实测范围 [0, 35.8], 均值 11.05),
   官方是**逐子载波 min-max** 后存盘 (范围 [0.035, 0.999], 均值 0.549)。
   不归一化直接喂模型, 官方权重的 BatchNorm 统计量完全对不上。
2. **死子载波**: 实测 240 维里 **39 维标准差 = 0** (ESP32 的 0 号和 27~37 号
   子载波是恒定的), 加上 tile 复制产生的冗余维。这些列会让 BatchNorm 除零得 NaN。
   默认剔除死列, 只保留活维度 (默认 192 维 = 3 板 × 64 真实子载波)。
3. **tile 冗余**: 64 -> 80 的 tile 复制使得 16/80 维是纯冗余,
   且破坏相邻子载波的相关结构 (实测活子载波相邻相关仅 0.393, 官方块内 0.849)。
   剔掉 tile 冗余后, 保留的正是真实测到的 64 个子载波。

标签口径
--------
kps 已经是 **像素/1000** (CANONICAL_PX=1000.0, keypoint_scale=1.0 表示不再缩放),
与官方 `keypoint_scale=1000.0` 的口径一致, 无需再缩放。
躯干尺度按官方锚点 0.218 对齐 (采集时已做), 这一点他的实现是对的。

用法
----
  # 转换整个目录
  python esp32_npz_adapter.py --data-dir D:/WiFi-CSI/wiflow-esp32/data/cv \
                              --out-dir D:/WiFi-CSI/wiflow-esp32/prep

  # 转换单个文件 + 过滤低可见度帧
  python esp32_npz_adapter.py --data-dir D:/.../cv --out-dir D:/.../prep \
                              --min-visibility 0.4 --max-frames 2000

  # 自检
  python esp32_npz_adapter.py --selftest
"""
import os
import sys
import json
import glob
import argparse
import pickle

import numpy as np

# ============================== 官方口径常量 ==============================
WINDOW_SIZE = 20          # 官方 config.npz: window_size=20
STRIDE = 20               # 官方 config.npz: stride=20 (原始 CSI 帧步长)
KEYPOINT_SCALE = 1000.0   # 官方 metadata.npz: keypoint_scale=1000.0
NUM_KEYPOINTS = 15

# 交接包 cv_collect.py 的常量
BOARD_WIDTH = 80          # 每板 tile 后的宽度
MODEL_WIDTH = 240         # 3 板 x 80
TORSO_ANCHOR = 0.218      # 官方躯干中位数锚点


# ============================== 工具 ==============================
def list_npz(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "*.npz")))


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    out = {}
    for k in d.files:
        v = d[k]
        if k == "meta":
            try:
                out[k] = json.loads(str(v[0]))
            except Exception:
                out[k] = {}
        else:
            out[k] = v
    return out


def find_dead_columns(csi, std_thresh=1e-6):
    """找出标准差为 0 的常量列（死子载波 + tile 冗余）。"""
    std = csi.std(axis=0)
    return np.where(std < std_thresh)[0], std


def build_feature_index(csi, drop_dead=True, std_thresh=1e-6, dead_mask=None):
    """确定保留哪些输入维度。

    交接包把每板 64 个真实子载波 tile 到 80 (复制前 16 个)。
    先按板拆出真实的 64 维, 再剔除其中的死列。

    dead_mask: 外部给定的全局死列集合 (跨文件统一)。
        **必须跨文件统一** —— 官方契约要求所有窗口同维,
        而死列是逐文件检测的 (不同录制里死的子载波可能不同),
        若各文件各自剔除, 拼接时会维度不一致。

    返回 (live_idx, info)
      live_idx  保留的全局列索引 (相对 csi 的 240 维)
      info      统计信息
    """
    n_boards = csi.shape[1] // BOARD_WIDTH
    dead_set = set(int(x) for x in (dead_mask if dead_mask is not None else []))

    if dead_mask is None:
        # 本文件内检测死列
        for bi in range(n_boards):
            real = csi[:, bi * BOARD_WIDTH:bi * BOARD_WIDTH + 64]
            dead_local, _ = find_dead_columns(real, std_thresh)
            dead_set.update(bi * BOARD_WIDTH + int(i) for i in dead_local)

    live_idx = []
    for bi in range(n_boards):
        for i in range(64):                      # 真实测量的 64 维
            g = bi * BOARD_WIDTH + i
            if g not in dead_set:
                live_idx.append(g)

    live_idx = np.asarray(live_idx, dtype=np.int64)
    dead_idx = np.asarray(sorted(dead_set), dtype=np.int64)
    info = {
        "n_boards": n_boards,
        "live_dim": int(len(live_idx)),
        "dead_dim": int(len(dead_idx)),
        "dead_indices": dead_idx.tolist(),
        "drop_dead": bool(drop_dead),
    }
    return live_idx, info


def detect_global_dead(csi_list, std_thresh=1e-6):
    """跨所有文件统一检测死列。

    规则: 一个列在**所有**文件里都是常量 -> 判定为死列。
    某些列只在个别录制里死, 但既然它是常量就不会贡献信息, 统一剔除更干净。
    """
    if not csi_list:
        return np.zeros(0, dtype=np.int64)
    n_cols = csi_list[0].shape[1]
    dead = []
    for c in range(n_cols):
        all_const = True
        for arr in csi_list:
            col = arr[:, c]
            if col.size == 0:
                continue
            if col.std() >= std_thresh:
                all_const = False
                break
        if all_const:
            dead.append(c)
    return np.asarray(dead, dtype=np.int64)


def minmax_normalize(amp):
    """按整段 (一个文件) 逐子载波做 min-max —— 与官方数据集一致。

    官方是按文件归一化, 不能逐窗口做。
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
    """(T, F) -> (N, F, window) + 锚点帧号。与 esp32_pipeline 同语义。"""
    T, F = amp.shape
    if T < window:
        return (np.zeros((0, F, window), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64))

    starts = np.arange(0, T - window + 1, stride, dtype=np.int64)
    # 官方格式是 (N, 特征, 时间) —— 特征维在前、时间维在后
    X = np.stack([amp[s:s + window].T for s in starts], axis=0).astype(np.float32)

    if anchor == "start":
        off = 0
    elif anchor == "center":
        off = window // 2
    elif anchor == "end":
        off = window - 1
    else:
        raise ValueError(f"anchor 必须是 start/center/end, 得到 {anchor!r}")
    anchor_frames = starts + off
    return X, starts, anchor_frames


# ============================== 转换 ==============================
def convert_file(npz_path, window=WINDOW_SIZE, stride=STRIDE, anchor="start",
                  drop_dead=True, min_visibility=0.0, max_frames=0, file_id=None,
                  dead_mask=None):
    """转换一个 npz -> (X, Y, meta, starts)。

    X (N, F, window) float32   CSI 窗口
    Y (N, 15, 2)   float32     每个窗口锚点帧的姿态标签
    """
    d = load_npz(npz_path)
    if "csi" not in d or "kps" not in d:
        return None

    csi = np.asarray(d["csi"], dtype=np.float32)
    kps = np.asarray(d["kps"], dtype=np.float32)
    vis = np.asarray(d["vis"], dtype=np.float32) if "vis" in d else np.ones(kps.shape[:2], np.float32)
    meta_raw = d.get("meta", {}) or {}

    T = min(len(csi), len(kps), len(vis))
    if max_frames and T > max_frames:
        T = max_frames
    csi, kps, vis = csi[:T], kps[:T], vis[:T]
    if T < window:
        return None

    # ---- 可见度过滤: 丢弃看不清的帧 ----
    frame_vis = vis.mean(axis=1)
    good_vis = frame_vis >= min_visibility if min_visibility > 0 else np.ones(T, bool)
    # 连续段切分: 只在连续合格帧上滑窗, 避免跨断点取窗口
    good_vis = good_vis & np.isfinite(csi).all(axis=1) & np.isfinite(kps).all(axis=(1, 2))

    # ---- 特征维度选择: 剔除 tile 冗余 + 死列 (dead_mask 跨文件统一) ----
    live_idx, finfo = build_feature_index(csi, drop_dead=drop_dead, dead_mask=dead_mask)
    csi_feat = csi[:, live_idx]

    # ---- 官方口径归一化: 逐子载波 min-max (整段一起做) ----
    amp_n = minmax_normalize(csi_feat)

    # ---- 滑窗 ----
    segments = _contiguous_runs(good_vis)
    all_X, all_Y, all_start, all_anchor = [], [], [], []
    for s, e in segments:
        if e - s < window:
            continue
        X, starts, anchors = sliding_windows(amp_n[s:e], window, stride, anchor)
        if len(X) == 0:
            continue
        all_X.append(X)
        all_Y.append(kps[s:e][anchors].astype(np.float32))
        all_start.append(starts + s)
        all_anchor.append(anchors + s)

    if not all_X:
        return None

    X = np.concatenate(all_X, axis=0)
    Y = np.concatenate(all_Y, axis=0)
    starts = np.concatenate(all_start)
    anchors = np.concatenate(all_anchor)

    # ---- 质量过滤: 标签必须有限 ----
    keep = np.isfinite(Y).all(axis=(1, 2))
    X, Y = X[keep], Y[keep]
    starts, anchors = starts[keep], anchors[keep]

    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=1)
    meta = {
        "npz": os.path.basename(npz_path),
        "file_id": file_id,
        "frames_total": int(T),
        "windows": int(len(X)),
        "windows_dropped": int((~keep).sum()),
        "feature_dim": int(X.shape[1]),
        "dead_dim": finfo["dead_dim"],
        "torso_median": float(np.nanmedian(torso)) if len(torso) else 0.0,
        "torso_anchor_ok": bool(abs(float(np.nanmedian(torso)) - TORSO_ANCHOR) < 0.02)
                           if len(torso) else False,
        "mean_visibility": float(vis.mean()),
        "rssi_nonzero_ratio": float((np.asarray(d.get("rssi", np.zeros((1, 3)))) != 0).mean())
                              if "rssi" in d else 0.0,
        "fps": float(meta_raw.get("fps_native", 0.0)),
        "clock_offset": float(meta_raw.get("clock_offset", 0.0)),
        "dropped_frames": int(meta_raw.get("dropped_frames", 0)),
        "source_meta": meta_raw,
    }
    return X, Y, meta, starts


def _contiguous_runs(mask):
    """把布尔 mask 拆成连续 True 段 [(start, end), ...]。"""
    runs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def build_dataset(data_dir, out_dir, window=WINDOW_SIZE, stride=STRIDE, anchor="start",
                  drop_dead=True, min_visibility=0.0, max_frames=0, max_files=0):
    """把一个目录的 npz 转成官方同构的 .npy 数据集。

    严格复刻官方布局 (与 esp32_pipeline.build_dataset 一致):
      - 第 f 个文件的窗口占据全局窗口号 [off_f, off_f + N_f)
      - all_keypoints 第 off_f + j 行 == 第 f 个文件第 j 个窗口的标签
      - file_mappings[csv]['start_idx'] == off_f
      - window_to_frame[j] = j (文件内帧号)
    """
    os.makedirs(out_dir, exist_ok=True)
    npzs = list_npz(data_dir)
    if not npzs:
        print(f"[错误] 目录里没有 npz: {data_dir}")
        return None

    all_X, all_Y = [], []
    all_w2f, all_w2fr = [], []
    file_ids, keypoints_files, dataset_names, window_ranges = [], [], [], []
    mappings = {}
    metas = []
    offset = 0

    # ---- 跨文件统一检测死列 ----
    # 必须统一: 官方契约要求所有窗口同维, 而死列是逐文件检测的。
    dead_mask = None
    if drop_dead:
        csi_list = []
        for p in npzs:
            if max_files and len(csi_list) >= max_files:
                break
            d = load_npz(p)
            if "csi" in d:
                csi_list.append(np.asarray(d["csi"], dtype=np.float32))
        dead_mask = detect_global_dead(csi_list)
        # 死列里有一部分落在每板 64~79 的 tile 冗余区, 它们本来就不保留,
        # 只有落在真实 64 维里的才真正占用输入维度。
        n_boards = csi_list[0].shape[1] // BOARD_WIDTH if csi_list else 3
        dead_real = [int(g) for g in dead_mask
                     if (g % BOARD_WIDTH) < 64]
        print(f"[死列] 跨 {len(csi_list)} 个文件统一检测: {len(dead_mask)} 维恒定")
        print(f"       其中落在真实 64 子载波内的死列 {len(dead_real)} 个: {dead_real}")
        print(f"       保留维度 = {n_boards} x (64 - {len(dead_real)//n_boards}) = "
              f"{n_boards * 64 - len(dead_real)}")

    for npz_path in npzs:
        if max_files and len(metas) >= max_files:
            break
        fid = len(metas)
        r = convert_file(npz_path, window=window, stride=stride, anchor=anchor,
                         drop_dead=drop_dead, min_visibility=min_visibility,
                         max_frames=max_frames, file_id=fid, dead_mask=dead_mask)
        if r is None:
            print(f"[skip] {os.path.basename(npz_path)}: 数据不足或解析失败")
            continue
        X, Y, meta, starts = r
        meta["file_id"] = fid
        metas.append(meta)

        n_win = len(X)
        all_X.append(X)
        all_Y.append(Y)
        all_w2f.append(np.full(n_win, fid, dtype=np.int64))
        all_w2fr.append(np.arange(n_win, dtype=np.int64))

        file_ids.append(f"{fid:03d}")
        keypoints_files.append(npz_path)
        dataset_names.append(os.path.splitext(os.path.basename(npz_path))[0])
        window_ranges.append([offset, offset + n_win])

        mappings[npz_path] = {
            "start_idx": int(offset),
            "end_idx": int(offset + n_win),
            "num_frames": int(n_win),
            "original_path": npz_path,
        }
        offset += n_win

        flag = "" if meta["torso_anchor_ok"] else "  [!]躯干标定偏差"
        print(f"[ok] {meta['npz']:<34} 帧={meta['frames_total']:>5} 窗口={n_win:>5} "
              f"维度={meta['feature_dim']:>4} 死维={meta['dead_dim']:>3} "
              f"可见度={meta['mean_visibility']:.2f} 躯干={meta['torso_median']:.3f}{flag}")

    if not all_X:
        print("没有成功转换任何文件")
        return None

    X = np.concatenate(all_X, axis=0).astype(np.float32)
    Y = np.concatenate(all_Y, axis=0).astype(np.float32)
    w2f = np.concatenate(all_w2f)
    w2fr = np.concatenate(all_w2fr)

    np.save(os.path.join(out_dir, "csi_windows.npy"), X)
    np.save(os.path.join(out_dir, "all_keypoints.npy"), Y)
    npz_save = lambda name, **kw: np.savez(os.path.join(out_dir, name), **kw)
    npz_save("window_info.npz", window_to_file=w2f, window_to_frame=w2fr)
    npz_save("file_info.npz",
             file_ids=np.asarray(file_ids, dtype=object),
             keypoints_files=np.asarray(keypoints_files, dtype=object),
             dataset_names=np.asarray(dataset_names, dtype=object),
             window_ranges=np.asarray(window_ranges))
    npz_save("config.npz", window_size=np.asarray(window), stride=np.asarray(stride),
             total_windows=np.asarray(len(X)), total_files=np.asarray(len(file_ids)))
    npz_save("metadata.npz", total_frames=np.asarray(len(Y)),
             num_keypoints=np.asarray(NUM_KEYPOINTS),
             num_files=np.asarray(len(file_ids)),
             keypoint_scale=np.asarray(KEYPOINT_SCALE),
             keep_keypoints=np.arange(NUM_KEYPOINTS))
    with open(os.path.join(out_dir, "file_mappings.pkl"), "wb") as f:
        pickle.dump(mappings, f)
    with open(os.path.join(out_dir, "adapter_meta.json"), "w", encoding="utf-8") as f:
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
def _make_fake_npz(root, n_files=3, T=400, n_boards=3, seed=0):
    """造假 npz（模拟交接包格式）用于契约验证。"""
    rng = np.random.RandomState(seed)
    os.makedirs(root, exist_ok=True)
    paths = []
    for fi in range(n_files):
        n_real = 64
        width = BOARD_WIDTH
        csi = np.zeros((T, n_boards * width), dtype=np.float32)
        for bi in range(n_boards):
            base = rng.rand(n_real) * 10 + 20
            t = np.arange(T)[:, None]
            amp = base[None, :] + rng.randn(T, n_real) * 0.5 + np.sin(t / 50.0 + rng.rand(n_real)) * 2
            # 制造几个死列
            amp[:, 0] = 3.0
            amp[:, 30:34] = 7.0
            # tile 到 80
            tiled = np.tile(amp, int(np.ceil(width / n_real)))[:, :width]
            csi[:, bi * width:(bi + 1) * width] = tiled

        kps = np.zeros((T, NUM_KEYPOINTS, 2), dtype=np.float32)
        for j in range(NUM_KEYPOINTS):
            kps[:, j, 0] = 320 + j * 12 + np.sin(np.arange(T) / 30.0 + j) * 20
            kps[:, j, 1] = 240 + np.cos(np.arange(T) / 25.0 + j * 0.7) * 25
        kps /= 1000.0
        vis = np.ones((T, NUM_KEYPOINTS), dtype=np.float32)

        path = os.path.join(root, f"cv_20261119_19{fi:04d}.npz")
        np.savez(path, csi=csi, ts=np.arange(T, dtype=np.float64), kps=kps, vis=vis,
                 rssi=np.full((T, n_boards), -70, dtype=np.int16),
                 meta=np.asarray([json.dumps({"fps_native": 25.0, "clock_offset": 0.001,
                                              "dropped_frames": 0})]))
        paths.append(path)
    return paths


def selftest():
    """验证 npz -> 官方同构 的契约是否正确。

    校验项:
      1. 特征维度: 剔除 tile 冗余 + 死列后的维度正确
      2. 归一化: 逐子载波 min-max, 与官方口径一致
      3. 滑窗形状/转置/锚点语义
      4. 端到端: 造假 npz -> build_dataset -> 用官方 dataset.py 加载,
         逐样本核对标签是否与源 npz 锚点帧一致
    """
    import tempfile
    import shutil
    print("=" * 70)
    print("npz 适配器自检")
    print("=" *70)

    tmp = tempfile.mkdtemp(prefix="npz_adapter_selftest_")
    raw = os.path.join(tmp, "raw")
    prep = os.path.join(tmp, "prep")
    try:
        _make_fake_npz(raw, n_files=3, T=400)

        # --- 1. 特征维度 ---
        d = load_npz(os.path.join(raw, os.listdir(raw)[0]))
        csi = d["csi"]
        live_idx, finfo = build_feature_index(csi, drop_dead=True)
        # 3 板 x (64 - 5 死列) = 3 x 59 = 177
        expect = 3 * (64 - 5)
        ok1 = len(live_idx) == expect
        print(f"  特征维度: 保留 {len(live_idx)} 维 (期望 {expect})  正确={ok1}")
        assert ok1, "特征维度不对"

        # --- 2. 归一化 ---
        amp = minmax_normalize(csi[:, live_idx])
        ok2 = (amp.min() == 0.0) and (amp.max() == 1.0)
        print(f"  归一化: 范围 [{amp.min():.4f}, {amp.max():.4f}] 正确={ok2}")
        assert ok2, "归一化不对"

        # --- 3. 滑窗 ---
        X, starts, anchors = sliding_windows(amp, WINDOW_SIZE, STRIDE, "start")
        ok3 = (X.shape[1:] == (len(live_idx), WINDOW_SIZE))
        ok3 = ok3 and np.allclose(X[0].T, amp[0:WINDOW_SIZE])
        print(f"  滑窗: 形状 {X.shape}  转置/锚点语义 正确={ok3}")
        assert ok3, "滑窗不对"

        # --- 4. 端到端 ---
        build_dataset(raw, prep, window=WINDOW_SIZE, stride=STRIDE, anchor="start")
        repo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "wiflow-repro", "repo")
        if os.path.isdir(repo):
            sys.path.insert(0, repo)
            from dataset import PreprocessedCSIKeypointsDataset
            ds = PreprocessedCSIKeypointsDataset(data_dir=prep, keypoint_scale=1000.0,
                                                 enable_temporal_clean=False)
            npzs = sorted(glob.glob(os.path.join(raw, "*.npz")))
            truth = []
            for p in npzs:
                dd = load_npz(p)
                truth.append(dd["kps"])

            ok4 = True
            for idx in [0, 7, len(ds) // 2, len(ds) - 1]:
                fi = int(ds.window_to_file[idx])
                frame = int(ds.window_to_frame[idx])
                # window_to_frame 是文件内"关键点帧序号"(官方语义)。
                # stride=20 表示每 20 个原始 CSI 帧对应 1 个关键点帧,
                # 且锚点在窗口起点 -> 关键点帧 frame 对应原始帧 frame*stride。
                raw_frame = frame * STRIDE
                got = ds[idx][1].numpy()
                want = truth[fi][raw_frame]
                same = np.allclose(got, want, atol=1e-5)
                ok4 = ok4 and same
                print(f"    窗口 {idx}: 文件={fi} 关键点帧={frame} 原始帧={raw_frame} 标签一致={same}")
            assert ok4, "标签与源 npz 不一致"
        else:
            print("    (跳过 dataset.py 端到端核对: 未找到 wiflow-repro/repo)")

        print("\n自检结果: 通过 ✓")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="npz -> 官方同构 npy 适配器")
    ap.add_argument("--data-dir", default="", help="npz 所在目录")
    ap.add_argument("--out-dir", default="", help="输出目录")
    ap.add_argument("--window", type=int, default=WINDOW_SIZE)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--anchor", choices=["start", "center", "end"], default="start")
    ap.add_argument("--keep-dead", action="store_true", help="保留死子载波（默认剔除）")
    ap.add_argument("--min-visibility", type=float, default=0.0,
                    help="帧级平均可见度阈值，低于则跳过（0=不过滤）")
    ap.add_argument("--max-frames", type=int, default=0, help="每个文件最多取多少帧（0=全部）")
    ap.add_argument("--max-files", type=int, default=0, help="最多转换多少个文件（0=全部）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if not args.data_dir or not args.out_dir:
        ap.error("需要 --data-dir 和 --out-dir（或用 --selftest）")

    build_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        window=args.window,
        stride=args.stride,
        anchor=args.anchor,
        drop_dead=not args.keep_dead,
        min_visibility=args.min_visibility,
        max_frames=args.max_frames,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()
