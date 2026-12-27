"""ESP32 动作数据集构建管线 (bout 协议版)
=============================================
把 usb_camera 的 npz 采集文件转成可直接喂降级适配模型的数据集。

与 esp32_npz_adapter.py 的区别
------------------------------
1. **按 bout 协议切窗**, 不是固定步长滑窗。
   采集协议: 一次采集 30s; 走动/躺下 25s 与 15s 各起一次 (2 个 bout),
   其余动作 25s/15s/5s 各一次 (3 个 bout)。窗口必须落在单个 bout 内,
   否则会混入动作边界。
2. **双轨标签**: 姿态回归 (15,2) + 动作分类 (13 类 one-hot)。
3. **LOSO 分组**: 输出 groups.npy (被试 id), 供留一被试划分。
4. **vis 掩码**随窗口一起输出, 供 loss 加权。
5. **逐段自归一化**特征 (可选): 跨被试泛化的关键手段。

输出 (与官方 dataset.py 契约兼容)
---------------------------------
    csi_windows.npy   (N, D, 20) float32   D = 156/192/240 视 --dim 模式
    poses.npy          (N, 15, 2) float32
    actions.npy        (N,) int64            13 类动作 id
    vis.npy            (N, 15) float32
    groups.npy         (N,) int64            被试 id (LOSO 用)
    window_info.npz    window_to_file / window_to_frame
    file_info.npz      file_ids / dataset_names / window_ranges / action_ids
    meta.json          类别清单、清洗统计、协议

用法
----
    python action_pipeline.py --data-dir D:/WiFi-CSI/usb_camera \
        --out-dir D:/WiFi-CSI/wiflow-esp32/prep_action \
        --include-deprecated \
        --dim cleaned
"""
import os
import re
import sys
import json
import argparse

import numpy as np

# ----------------------------------------------------------------------
# 动作类别定义
# ----------------------------------------------------------------------
ACTION_NAMES = [
    "still",         # 静止
    "walk_fwd",      # 前后走
    "walk_side",     # 左右走
    "hand_left",     # 左侧抬
    "hand_right",    # 右侧抬
    "hand_lf",       # 左前抬
    "hand_rf",       # 右前抬
    "both_hands",    # 抬双手
    "turn",          # 转身 (左右合并)
    "bend",          # 弯腰
    "sit_stand",     # 坐站
    "squat_stand",   # 蹲站
    "lie_down",      # 躺下起来
]
ACTION_CN = {
    "still": "静止", "walk_fwd": "前后走", "walk_side": "左右走",
    "hand_left": "左侧抬", "hand_right": "右侧抬", "hand_lf": "左前抬",
    "hand_rf": "右前抬", "both_hands": "抬双手", "turn": "转身",
    "bend": "弯腰", "sit_stand": "坐站", "squat_stand": "蹲站",
    "lie_down": "躺下起来",
}
ACTION_TO_ID = {n: i for i, n in enumerate(ACTION_NAMES)}

# 采集协议: (动作 -> bout 起始秒列表)
# 走动/躺下 2 个 bout (25s, 15s), 其余 3 个 bout (25s, 15s, 5s)
TWO_BOUT_ACTIONS = {"walk_fwd", "walk_side", "lie_down"}


def action_from_filename(fn):
    """文件名 -> 动作 id。命名不统一, 这里做容错匹配。"""
    s = os.path.splitext(fn)[0]
    s = re.sub(r"^\d+", "", s)
    # 长名优先, 避免 "前后走" 被 "前后" 抢走
    rules = [
        ("both_hands", ["抬双手", "双手举"]),
        ("walk_fwd", ["前后走", "前后"]),
        ("walk_side", ["左右走", "左右"]),
        ("hand_lf", ["左前抬"]),
        ("hand_rf", ["右前抬"]),
        ("hand_left", ["左侧抬"]),
        ("hand_right", ["右侧抬"]),
        ("bend", ["弯腰"]),
        ("turn", ["转身"]),
        ("sit_stand", ["坐站"]),
        ("squat_stand", ["蹲站"]),
        ("lie_down", ["躺下"]),
        ("still", ["静止"]),
    ]
    for name, keys in rules:
        for k in keys:
            if k in s:
                return name
    return None


def bout_starts(action):
    """该动作的 bout 起始秒。

    ⚠️ 方向: 采集协议说的"25s 开始做"是**从文件结尾往回数**
    (30 秒文件, 距结束 25 秒 = 第 5 秒)。实测所有文件的活跃段都落在
    第 5/15/25 秒 (数据驱动检测, 模式高度一致), 所以这里用正向秒数。

    走动/躺下 2 个 bout, 其余 3 个。
    """
    if action in TWO_BOUT_ACTIONS:
        return [5.0, 15.0]
    return [5.0, 15.0, 25.0]


def subject_of(fn):
    """文件名前缀数字 = 被试 id。"""
    m = re.match(r"^(\d+)", os.path.splitext(fn)[0])
    return int(m.group(1)) if m else -1


# ----------------------------------------------------------------------
# 特征维度构建
# ----------------------------------------------------------------------
BOARD_WIDTH = 80          # 每板 tile 后的宽度 (昌乐 resample_64_to_80)
REAL_SUBS = 64            # 每板真实子载波数
N_BOARDS = 3


def split_boards(csi):
    """(T, 240) -> [(T, 64), (T, 64), (T, 64)] 去掉 tile 冗余。"""
    out = []
    for b in range(N_BOARDS):
        seg = csi[:, b * BOARD_WIDTH:b * BOARD_WIDTH + REAL_SUBS]
        out.append(seg)
    return out


def detect_dead_columns(csi_list, std_thresh=1e-6):
    """跨文件统一检测死列。

    死列数量随数据源变化 (实测: usb_camera 39 个, 昌乐 cv 数据 0 个),
    必须逐数据集检测, 不能硬编码。
    """
    dead = set()
    for csi in csi_list:
        for b in range(N_BOARDS):
            seg = csi[:, b * BOARD_WIDTH:b * BOARD_WIDTH + REAL_SUBS]
            for i in range(REAL_SUBS):
                if seg[:, i].std() < std_thresh:
                    dead.add(b * REAL_SUBS + i)
    return np.array(sorted(dead), dtype=np.int64)


def build_feature_index(mode, dead_mask=None):
    """返回 (live_idx, info)。

    mode:
        cleaned   只保留每板真实活子载波 -> 3 x (64 - 死列数)
        real64    每板保留全部 64 个真实子载波 (含死列)
        raw240    完全不处理, 直接给 240 维 (含 tile 冗余) —— 消融对照用
    """
    if mode == "raw240":
        idx = np.arange(N_BOARDS * BOARD_WIDTH, dtype=np.int64)
        return idx, {"mode": mode, "n_features": len(idx), "dead_dropped": 0}

    dead = set(int(x) for x in (dead_mask if dead_mask is not None else []))
    idx = []
    for b in range(N_BOARDS):
        for i in range(REAL_SUBS):
            if mode == "cleaned" and (b * REAL_SUBS + i) in dead:
                continue
            idx.append(b * BOARD_WIDTH + i)
    idx = np.asarray(idx, dtype=np.int64)
    return idx, {"mode": mode, "n_features": len(idx), "dead_dropped": len(dead)}


# ----------------------------------------------------------------------
# 归一化
# ----------------------------------------------------------------------
def minmax_normalize(amp):
    """逐子载波 min-max, 整段一起做 —— 与官方口径一致。"""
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


def self_normalize(seg):
    """逐段自归一化: 减去自身均值、除以自身标准差。

    跨被试泛化的关键 —— 消掉站位/体型造成的个体级绝对偏移。
    部署时天然可行: 每个窗口自己算, 不需要全局统计量。
    """
    mu = seg.mean(axis=0, keepdims=True)
    sd = seg.std(axis=0, keepdims=True)
    return (seg - mu) / (sd + 1e-6)


# ----------------------------------------------------------------------
# 单文件处理
# ----------------------------------------------------------------------
def bout_duration(action, bs):
    """bout 的时长 (秒)。

    实测 (数据驱动检测 56 个文件): 每段动作平均 3.28 秒,
    分布 1~7 秒, 众数 3 秒。这里取 4 秒, 略放宽以覆盖完整动作。
    """
    return 4.0


def process_file(path, live_idx, window, stride_sec, anchor, min_visibility,
                 weight=1.0, save_selfnorm=False):
    """一个 npz -> 若干窗口。返回 dict 或 None。

    时间轴统一用**帧号**计算, 秒只用来定位 bout 边界:
        fps = (T-1) / (t[-1] - t[0])
        帧号 = 秒 * fps
    """
    d = np.load(path, allow_pickle=True)
    if "csi" not in d or "kps" not in d:
        return None

    fn = os.path.basename(path)
    action = action_from_filename(fn)
    if action is None:
        return None
    action_id = ACTION_TO_ID[action]

    csi = np.asarray(d["csi"], dtype=np.float32)
    kps = np.asarray(d["kps"], dtype=np.float32)
    vis = np.asarray(d["vis"], dtype=np.float32) if "vis" in d else np.ones(kps.shape[:2], np.float32)
    ts = np.asarray(d["ts"], dtype=np.float64)
    T = min(len(csi), len(kps), len(vis), len(ts))
    if T < window:
        return None
    csi, kps, vis, ts = csi[:T], kps[:T], vis[:T], ts[:T]

    t = ts - ts[0]
    dur = float(t[-1])
    if dur <= 0:
        return None
    fps = (T - 1) / dur

    # 逐子载波 min-max (整段一起做, 与官方口径一致)
    # live_idx 决定保留哪些列: cleaned=剔除死列与 tile 冗余 / real64=只去 tile 冗余
    #                           raw240=全部保留 (消融对照)
    amp = minmax_normalize(csi[:, live_idx])

    stride = max(1, int(round(stride_sec * fps)))
    X, Y, V, START, ANCHOR, BOUT, SELF = [], [], [], [], [], [], []

    for bi, bs in enumerate(bout_starts(action)):
        b0 = int(round(bs * fps))                    # bout 起始帧
        b1 = int(round((bs + bout_duration(action, bs)) * fps))  # bout 结束帧
        if b0 >= T:
            continue
        b1 = min(b1, T)
        if b1 - b0 < window:
            continue

        i0 = b0
        while i0 + window <= b1:
            i1 = i0 + window
            seg_vis = vis[i0:i1].mean()
            if seg_vis < min_visibility:
                i0 += stride
                continue
            X.append(amp[i0:i1].T)                       # (D, window)
            Y.append(kps[i1 - 1].astype(np.float32))     # 窗口末帧姿态
            V.append(vis[i1 - 1].astype(np.float32))
            START.append(i0)
            ANCHOR.append(i1 - 1)
            BOUT.append(bi)
            if save_selfnorm:
                SELF.append(self_normalize(amp[i0:i1]).T)
            i0 += stride

    if not X:
        return None

    return {
        "file": fn,
        "X": np.stack(X).astype(np.float32),
        "Y": np.stack(Y).astype(np.float32),
        "V": np.stack(V).astype(np.float32),
        "starts": np.asarray(START, dtype=np.int64),
        "anchors": np.asarray(ANCHOR, dtype=np.int64),
        "bout": np.asarray(BOUT, dtype=np.int64),
        "selfnorm": np.stack(SELF).astype(np.float32) if SELF else None,
        "action": action,
        "action_id": action_id,
        "subject": subject_of(fn),
        "weight": weight,
        "duration": dur,
        "n_frames": int(T),
    }


# ----------------------------------------------------------------------
def collect_files(data_dir, include_deprecated=False):
    files = []
    for fn in sorted(os.listdir(data_dir)):
        if fn.endswith(".npz"):
            files.append((os.path.join(data_dir, fn), 1.0))
    dep = os.path.join(data_dir, "usb_废弃")
    if include_deprecated and os.path.isdir(dep):
        for fn in sorted(os.listdir(dep)):
            if not fn.endswith(".npz"):
                continue
            if fn.startswith("cv_"):      # 录制中断的残片
                continue
            w = 0.5 if fn in ("1躺下起来.npz", "1静止15s.npz") else 1.0
            files.append((os.path.join(dep, fn), w))
    return files


def main():
    ap = argparse.ArgumentParser(description="ESP32 动作数据集构建")
    ap.add_argument("--data-dir", default=r"D:\WiFi-CSI\usb_camera")
    ap.add_argument("--out-dir", default=r"D:\WiFi-CSI\wiflow-esp32\prep_action")
    ap.add_argument("--include-deprecated", action="store_true")
    ap.add_argument("--dim", default="cleaned", choices=["cleaned", "real64", "raw240"])
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--stride-sec", type=float, default=1.0)
    ap.add_argument("--min-visibility", type=float, default=0.0)
    ap.add_argument("--save-selfnorm", action="store_true")
    args = ap.parse_args()

    files = collect_files(args.data_dir, args.include_deprecated)
    print("找到 %d 个采集文件 (含废弃目录: %s)" % (len(files), args.include_deprecated))
    if not files:
        sys.exit("没有找到采集文件")

    # ---- 第一遍: 载入 + 跨文件统一检测死列 ----
    print("\n[1/4] 载入文件并检测死列 ...")
    raw = []
    for path, w in files:
        d = np.load(path, allow_pickle=True)
        if "csi" not in d:
            continue
        raw.append((path, w, np.asarray(d["csi"], dtype=np.float32)))
    csi_list = [r[2] for r in raw]
    dead = detect_dead_columns(csi_list)
    print("      全局死列 %d 个 (落在每板真实 64 维内)" % len(dead))
    for b in range(N_BOARDS):
        print("        板%d: %s" % (b, [i for i in range(REAL_SUBS) if b * REAL_SUBS + i in set(dead.tolist())]))

    live_idx, finfo = build_feature_index(args.dim, dead)
    print("      特征维度: %s -> %d 维" % (args.dim, len(live_idx)))

    # ---- 第二遍: 切窗 ----
    print("\n[2/4] 按 bout 协议切窗 ...")
    results = []
    for path, w, _ in raw:
        r = process_file(path, live_idx, args.window, args.stride_sec, "end",
                         args.min_visibility, weight=w, save_selfnorm=args.save_selfnorm)
        if r is None:
            print("      [skip] %s" % os.path.basename(path))
            continue
        results.append(r)
    if not results:
        sys.exit("没有切出任何窗口")

    # ---- 第三遍: 汇总 ----
    print("\n[3/4] 汇总 ...")
    X = np.concatenate([r["X"] for r in results], axis=0)
    Y = np.concatenate([r["Y"] for r in results], axis=0)
    V = np.concatenate([r["V"] for r in results], axis=0)
    A = np.concatenate([np.full(len(r["X"]), r["action_id"], np.int64) for r in results])
    G = np.concatenate([np.full(len(r["X"]), r["subject"], np.int64) for r in results])
    B = np.concatenate([r["bout"] for r in results])
    Wt = np.concatenate([np.full(len(r["X"]), r["weight"], np.float32) for r in results])
    w2f = np.concatenate([np.full(len(r["X"]), i, np.int64) for i, r in enumerate(results)])
    w2fr = np.concatenate([r["anchors"] for r in results])
    SN = np.concatenate([r["selfnorm"] for r in results], axis=0) if args.save_selfnorm else None

    print("      窗口总数: %d" % len(X))
    print("      X %s  Y %s" % (X.shape, Y.shape))
    print("      被试: %s" % sorted(set(G.tolist())))
    print("      动作分布:")
    for i, name in enumerate(ACTION_NAMES):
        n = int((A == i).sum())
        if n:
            subj = sorted(set(G[A == i].tolist()))
            print("        %-12s %4d 窗  被试 %s" % (name, n, subj))
    print("      每被试窗口数: %s" % {int(s): int((G == s).sum()) for s in sorted(set(G.tolist()))})

    # ---- 第四遍: 落盘 ----
    print("\n[4/4] 写入 %s ..." % args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "csi_windows.npy"), X)
    np.save(os.path.join(args.out_dir, "poses.npy"), Y)
    np.save(os.path.join(args.out_dir, "actions.npy"), A)
    np.save(os.path.join(args.out_dir, "vis.npy"), V)
    np.save(os.path.join(args.out_dir, "groups.npy"), G)
    np.save(os.path.join(args.out_dir, "bouts.npy"), B)
    np.save(os.path.join(args.out_dir, "weights.npy"), Wt)
    if SN is not None:
        np.save(os.path.join(args.out_dir, "csi_windows_selfnorm.npy"), SN)
    np.savez(os.path.join(args.out_dir, "window_info.npz"),
             window_to_file=w2f, window_to_frame=w2fr)
    np.savez(os.path.join(args.out_dir, "file_info.npz"),
             file_ids=np.array([r["file"] for r in results]),
             dataset_names=np.array([r["action"] for r in results]),
             action_ids=np.array([r["action_id"] for r in results]),
             subjects=np.array([r["subject"] for r in results]),
             window_ranges=np.array([[0, len(r["X"])] for r in results]))

    meta = {
        "n_windows": int(len(X)),
        "feature_dim": int(X.shape[1]),
        "window": int(args.window),
        "dim_mode": args.dim,
        "stride_sec": float(args.stride_sec),
        "dead_columns": dead.tolist(),
        "dead_dropped": int(finfo["dead_dropped"]),
        "action_names": ACTION_NAMES,
        "action_cn": ACTION_CN,
        "subjects": sorted(set(G.tolist())),
        "bout_protocol": {a: bout_starts(a) for a in TWO_BOUT_ACTIONS},
        "files": [{"file": r["file"], "action": r["action"], "subject": r["subject"],
                   "n_windows": int(len(r["X"])), "weight": r["weight"],
                   "duration": r["duration"]} for r in results],
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("      完成。meta.json 记录了类别清单、清洗统计、bout 协议、每个文件的权重。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
