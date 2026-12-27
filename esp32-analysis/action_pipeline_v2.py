"""ESP32 动作数据集构建管线 v2 —— 按晋安确认的协议重切

协议确认 (晋安 + 数据驱动检测一致)
------------------------------------
    一次采集 30 秒, 包含 3 个动作重复
    动作峰值集中在第 6-8、16-18、26-28 秒
    动作之间静止约 5 秒
    → 动作段起点 ≈ 5 / 15 / 25 秒, 每段约 3 秒
    走动/躺下只做 2 次重复 (起点 5 / 15 秒)

划分原则 (晋安提出)
------------------
    **同一录制片段不能同时进入训练和测试** —— 否则泄漏, 准确率虚高。
    实现: 每个文件的 3 个重复是 3 个独立"片段组", 用第 2、3 组训练,
    第 1 组测试; 跨被试再做留一划分。

切分不依赖硬编码时间 —— 用关键点运动量**数据驱动**检测每段动作的完整范围,
这样即使下一批录制节奏变了也能自动对齐。
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np

# ----------------------------------------------------------------------
# 动作类别
# ----------------------------------------------------------------------
ACTION_NAMES = [
    "still", "walk_fwd", "walk_side", "hand_left", "hand_right", "hand_lf",
    "hand_rf", "both_hands", "turn", "bend", "sit_stand", "squat_stand",
    "lie_down",
]
ACTION_CN = {
    "still": "静止", "walk_fwd": "前后走", "walk_side": "左右走",
    "hand_left": "左侧抬", "hand_right": "右侧抬", "hand_lf": "左前抬",
    "hand_rf": "右前抬", "both_hands": "抬双手", "turn": "转身",
    "bend": "弯腰", "sit_stand": "坐站", "squat_stand": "蹲站",
    "lie_down": "躺下起来",
}
ACTION_TO_ID = {n: i for i, n in enumerate(ACTION_NAMES)}

# 走动/躺下只做 2 次重复, 其余 3 次
TWO_REPEAT_ACTIONS = {"walk_fwd", "walk_side", "lie_down"}

BOARD_WIDTH = 80
REAL_SUBS = 64
N_BOARDS = 3


def action_from_filename(fn):
    """文件名 -> 动作 id。"""
    s = re.sub(r"^\d+", "", os.path.splitext(fn)[0])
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


def subject_of(fn):
    m = re.match(r"^(\d+)", os.path.splitext(fn)[0])
    return int(m.group(1)) if m else -1


# ----------------------------------------------------------------------
# ★ 数据驱动的动作段检测
# ----------------------------------------------------------------------
def detect_action_segments(kps, ts, dur, min_len=1.0, gap_tol=2.5, max_len=6.0):
    """从关键点运动量找出每段动作的完整范围。

    返回 [(起秒, 止秒), ...]。不用硬编码协议, 换录制节奏也自动对齐。

    做法:
      1. 逐秒算关键点平均位移
      2. 用阈值分开"动"和"不动" (静止底噪的 3 倍)
      3. 合并间隔 <= gap_tol 秒的相邻段
      4. 丢弃短于 min_len 秒、或长于 max_len 秒的段
         (实测每段动作约 3 秒, 超过 6 秒的多半是把间隔也吃进去了)
    """
    step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=2).mean(axis=1)
    t = ts - ts[0]
    nb = int(np.ceil(dur))
    per_sec = np.full(nb, np.nan)
    for i in range(nb):
        m = (t >= i) & (t < i + 1)
        if m.sum() > 1:
            per_sec[i] = step[m].mean()
    valid = ~np.isnan(per_sec)
    if valid.sum() < 3:
        return []

    vals = per_sec[valid]
    base = np.percentile(vals, 25)
    thr = max(base * 3.0, base + 0.3 * (vals.max() - base))
    if vals.max() <= thr * 1.05:
        return []                       # 全程没有明显运动 (静止文件)

    active = valid & (per_sec > thr)
    segs = []
    i = 0
    while i < nb:
        if active[i]:
            j = i
            while j + 1 < nb and (active[j + 1] or
                                  (j + 2 < nb and active[j + 2])):
                j += 1
            segs.append([i, j + 1])
            i = j + 1
        else:
            i += 1

    # 合并间隔小的段
    merged = [list(segs[0])] if segs else []
    for s in segs[1:]:
        if s[0] - merged[-1][1] <= gap_tol:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    # 过长的段切回: 保留前后各一段 (去掉中间的静止间隔)
    out = []
    for a, b in merged:
        if b - a <= max_len:
            out.append((a, b))
        else:
            mid = (a + b) // 2
            if mid - a >= min_len and b - mid >= min_len:
                out.append((a, mid))
                out.append((mid, b))
            else:
                out.append((a, b))
    return [(a, b) for a, b in out if b - a >= min_len]


def segment_for_action(kps, ts, dur, action):
    """检测动作段。静止文件按固定间隔切 (它没有动作, 但要切出对照片段)。"""
    if action == "still":
        # 静止: 切成 3 段, 与其他动作的片段位置对齐
        n = 3
        out = []
        for i in range(n):
            b0 = 5.0 + i * 10.0
            b1 = min(b0 + 3.0, dur)
            if b1 - b0 >= 1.0:
                out.append((b0, b1))
        return out
    return detect_action_segments(kps, ts, dur)


# ----------------------------------------------------------------------
# 特征维度
# ----------------------------------------------------------------------
def detect_dead_columns(csi_list, std_thresh=1e-6):
    """跨文件统一检测死列 (随数据源变化, 必须逐数据集检测)。"""
    dead = set()
    for csi in csi_list:
        for b in range(N_BOARDS):
            seg = csi[:, b * BOARD_WIDTH:b * BOARD_WIDTH + REAL_SUBS]
            for i in range(REAL_SUBS):
                if seg[:, i].std() < std_thresh:
                    dead.add(b * REAL_SUBS + i)
    return np.asarray(sorted(dead), dtype=np.int64)


def build_feature_index(mode, dead_mask=None):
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
    return np.asarray(idx, dtype=np.int64), {
        "mode": mode, "n_features": len(idx), "dead_dropped": len(dead)}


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
    """逐段自归一化: 消掉站位/朝向造成的个体级绝对偏移。"""
    return (seg - seg.mean(axis=0, keepdims=True)) / (seg.std(axis=0, keepdims=True) + 1e-6)


# ----------------------------------------------------------------------
# 单文件
# ----------------------------------------------------------------------
def process_file(path, live_idx, window, stride_sec, min_visibility,
                 weight=1.0, save_selfnorm=False, max_seg_sec=4.0):
    d = np.load(path, allow_pickle=True)
    if "csi" not in d or "kps" not in d:
        return None
    fn = os.path.basename(path)
    action = action_from_filename(fn)
    if action is None:
        return None

    csi = np.asarray(d["csi"], dtype=np.float32)
    kps = np.asarray(d["kps"], dtype=np.float32)
    vis = np.asarray(d["vis"], dtype=np.float32) if "vis" in d else np.ones(kps.shape[:2], np.float32)
    ts = np.asarray(d["ts"], dtype=np.float64)
    T = min(len(csi), len(kps), len(vis), len(ts))
    if T < window:
        return None
    csi, kps, vis, ts = csi[:T], kps[:T], vis[:T], ts[:T]
    dur = float(ts[-1] - ts[0])
    if dur <= 0:
        return None
    fps = (T - 1) / dur

    amp = minmax_normalize(csi[:, live_idx])
    stride = max(1, int(round(stride_sec * fps)))

    segs = segment_for_action(kps.astype(np.float64), ts, dur, action)
    if not segs:
        return None

    X, Y, V, FR, GROUP, SEG = [], [], [], [], [], []
    for gi, (b0, b1) in enumerate(segs):
        i0 = int(round(b0 * fps))
        i1 = min(int(round(b1 * fps)), T)
        if i1 - i0 < window:
            continue
        # 段内再切小窗
        j = i0
        while j + window <= i1:
            seg_vis = vis[j:j + window].mean()
            if seg_vis >= min_visibility:
                X.append(amp[j:j + window].T)
                Y.append(kps[j + window - 1].astype(np.float32))
                V.append(vis[j + window - 1].astype(np.float32))
                FR.append(j)
                GROUP.append(gi)              # 第几个重复 (0/1/2)
                SEG.append(gi)
                if save_selfnorm:
                    pass
            j += stride
        # 段太短放不下一个窗口时, 退化成用整段 (缩短窗口)
        if i1 - i0 >= window * 0.6 and not X:
            w2 = max(4, i1 - i0)
            X.append(amp[i0:i0 + w2].T)
            Y.append(kps[i0 + w2 - 1].astype(np.float32))
            V.append(vis[i0 + w2 - 1].astype(np.float32))
            FR.append(i0)
            GROUP.append(gi)
            SEG.append(gi)

    if not X:
        return None
    W = max(x.shape[1] for x in X)
    # 窗口长度统一 (短的补零)
    Xp = []
    for x in X:
        if x.shape[1] < W:
            x = np.pad(x, ((0, 0), (0, W - x.shape[1])), mode="edge")
        Xp.append(x[:, :W])

    SN = None
    if save_selfnorm:
        SN = []
        for x in Xp:
            z = self_normalize(x.T).T
            SN.append(z.astype(np.float32))

    return {
        "file": fn,
        "X": np.stack(Xp).astype(np.float32),
        "Y": np.stack(Y).astype(np.float32),
        "V": np.stack(V).astype(np.float32),
        "frames": np.asarray(FR, dtype=np.int64),
        "group": np.asarray(GROUP, dtype=np.int64),
        "action": action,
        "action_id": ACTION_TO_ID[action],
        "subject": subject_of(fn),
        "weight": weight,
        "duration": dur,
        "n_frames": T,
        "n_segments": len(segs),
        "segments": [(round(a, 1), round(b, 1)) for a, b in segs],
        "selfnorm": np.stack(SN) if SN else None,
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
            if not fn.endswith(".npz") or fn.startswith("cv_"):
                continue
            w = 0.5 if fn in ("1躺下起来.npz", "1静止15s.npz") else 1.0
            files.append((os.path.join(dep, fn), w))
    return files


def main():
    ap = argparse.ArgumentParser(description="ESP32 动作数据集构建 v2")
    ap.add_argument("--data-dir", default=r"D:\WiFi-CSI\usb_camera")
    ap.add_argument("--out-dir", default=r"D:\WiFi-CSI\wiflow-esp32\prep_action")
    ap.add_argument("--include-deprecated", action="store_true")
    ap.add_argument("--dim", default="cleaned", choices=["cleaned", "real64", "raw240"])
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--stride-sec", type=float, default=0.5)
    ap.add_argument("--min-visibility", type=float, default=0.0)
    ap.add_argument("--save-selfnorm", action="store_true")
    args = ap.parse_args()

    files = collect_files(args.data_dir, args.include_deprecated)
    print("找到 %d 个采集文件" % len(files))
    if not files:
        sys.exit("没有找到采集文件")

    print("\n[1/4] 检测死列 ...")
    raw = []
    for path, w in files:
        d = np.load(path, allow_pickle=True)
        if "csi" in d:
            raw.append((path, w, np.asarray(d["csi"], dtype=np.float32)))
    dead = detect_dead_columns([r[2] for r in raw])
    live_idx, finfo = build_feature_index(args.dim, dead)
    print("      死列 %d 个 -> 特征 %d 维" % (len(dead), len(live_idx)))

    print("\n[2/4] 数据驱动检测动作段并切窗 ...")
    results = []
    for path, w, _ in raw:
        r = process_file(path, live_idx, args.window, args.stride_sec,
                         args.min_visibility, weight=w,
                         save_selfnorm=args.save_selfnorm)
        if r is None:
            print("      [skip] %s" % os.path.basename(path))
            continue
        results.append(r)
        print("      %-20s %-12s %d 段 %s -> %d 窗"
              % (r["file"][:18], r["action"], r["n_segments"],
                 str(r["segments"][:3]), len(r["X"])))
    if not results:
        sys.exit("没有切出任何窗口")

    print("\n[3/4] 汇总 ...")
    X = np.concatenate([r["X"] for r in results])
    Y = np.concatenate([r["Y"] for r in results])
    V = np.concatenate([r["V"] for r in results])
    A = np.concatenate([np.full(len(r["X"]), r["action_id"], np.int64) for r in results])
    G = np.concatenate([np.full(len(r["X"]), r["subject"], np.int64) for r in results])
    GR = np.concatenate([r["group"] for r in results])           # 重复序号 0/1/2
    Wt = np.concatenate([np.full(len(r["X"]), r["weight"], np.float32) for r in results])
    w2f = np.concatenate([np.full(len(r["X"]), i, np.int64) for i, r in enumerate(results)])
    SN = np.concatenate([r["selfnorm"] for r in results]) if args.save_selfnorm else None

    print("      窗口 %d  X %s" % (len(X), X.shape))
    print("      被试 %s" % sorted(set(G.tolist())))
    print("      重复组分布: %s" % dict(collections.Counter(GR.tolist())))
    print("      动作分布:")
    for i, name in enumerate(ACTION_NAMES):
        n = int((A == i).sum())
        if n:
            print("        %-12s %4d 窗" % (name, n))

    print("\n[4/4] 写入 %s ..." % args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "csi_windows.npy"), X)
    np.save(os.path.join(args.out_dir, "poses.npy"), Y)
    np.save(os.path.join(args.out_dir, "actions.npy"), A)
    np.save(os.path.join(args.out_dir, "vis.npy"), V)
    np.save(os.path.join(args.out_dir, "groups.npy"), G)
    np.save(os.path.join(args.out_dir, "repeats.npy"), GR)
    np.save(os.path.join(args.out_dir, "weights.npy"), Wt)
    if SN is not None:
        np.save(os.path.join(args.out_dir, "csi_windows_selfnorm.npy"), SN)
    np.savez(os.path.join(args.out_dir, "window_info.npz"),
             window_to_file=w2f, window_to_frame=np.concatenate([r["frames"] for r in results]))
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
        "dead_columns": dead.tolist(),
        "action_names": ACTION_NAMES,
        "action_cn": ACTION_CN,
        "subjects": sorted(set(G.tolist())),
        "split_protocol": "数据驱动检测动作段; 同一录制片段不同时进训练和测试 "
                          "(用 repeats 字段: 0=第1次重复, 1=第2次, 2=第3次)",
        "files": [{"file": r["file"], "action": r["action"], "subject": r["subject"],
                   "n_windows": int(len(r["X"])), "segments": r["segments"],
                   "weight": r["weight"]} for r in results],
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("      完成。meta.json 记录了类别清单、清洗统计、检测到的动作段。")
    return 0


if __name__ == "__main__":
    import collections
    sys.exit(main())
