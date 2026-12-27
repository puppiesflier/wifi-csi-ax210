"""
ESP32 动作响应可行性验证
=========================
判断标准 (来自工作记录):
    挥手的运动能量 >= 静止的 2 倍  ->  路线 A 继续
    否则换动作或换站位

输入格式 (ESP32 串口 CSV, 每帧一行):
    seq,nsub,rssi,real0,imag0,real1,imag1,...,realN,imagN
    字段总数 = 3 + 2 * nsub

用法
----
    # 1) 批量分析一个目录 (按文件名标签自动分组)
    python esp32_feasibility.py --data-dir D:/WiFi-CSI/esp32-analysis/data

    # 2) 只看两个文件对比
    python esp32_feasibility.py --file static_001.csv --file wave_001.csv

    # 3) 手动指定每组的文件
    python esp32_feasibility.py --group 静止:a.csv,b.csv --group 挥手:c.csv,d.csv

    # 4) 换运动能量定义 (见 --metric)
    python esp32_feasibility.py --data-dir DIR --metric delta
"""
import os
import re
import sys
import json
import argparse
from collections import defaultdict

import numpy as np

# ----------------------------------------------------------------------
# 文件名标签 -> 类别
# 支持 wave_p1_posA_001.csv / static_p1_posA_001.csv / walk_... / squat_...
# ----------------------------------------------------------------------
LABEL_PATTERNS = [
    ("wave", ["wave", "swing", "hand", "挥"]),
    ("static", ["static", "still", "idle", "stand", "quiet", "rest", "静"]),
    ("walk", ["walk", "walking", "move", "步"]),
    ("squat", ["squat", "crouch", "sit", "蹲"]),
]


def infer_label(filename):
    """从文件名推断类别标签。"""
    name = os.path.basename(filename).lower()
    for label, keys in LABEL_PATTERNS:
        for k in keys:
            if k in name:
                return label
    return "unknown"


# ----------------------------------------------------------------------
# CSV 解析
# ----------------------------------------------------------------------
def load_esp32_csv(path):
    """读取 ESP32 串口 CSV，返回 (幅度 [T, nsub], rssi [T])。

    幅度 = sqrt(re^2 + im^2)，只用幅度（相位被 CFO/SFO 严重污染）。
    """
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"没有解析到有效数据行: {path}")

    arr = np.asarray(rows, dtype=np.float64)
    nsub = int(arr[0, 1])

    # 字段: seq(0) nsub(1) rssi(2) 然后 real/imag 交替
    vals = arr[:, 3:]
    n_pairs = min(vals.shape[1] // 2, nsub)
    re = vals[:, :n_pairs]
    im = vals[:, 1:n_pairs + 1]

    amp = np.sqrt(re ** 2 + im ** 2)          # [T, nsub]
    rssi = arr[:, 2]
    return amp, rssi


# ----------------------------------------------------------------------
# 运动能量
# ----------------------------------------------------------------------
def motion_energy(amp, metric="delta"):
    """计算整段信号的运动能量（逐帧标量序列）。

    物理含义: 静止时 CSI 幅度只在噪声范围内抖动; 人体活动时
    多径结构被改变, 幅度帧间差显著增大。

    metric:
      delta - 相邻帧幅度差的均值 (默认, 对整体增益变化不敏感)
      std   - 各子载波幅度的帧间标准差
      raw   - 幅度本身的方差
    """
    if metric == "delta":
        return np.abs(np.diff(amp, axis=0)).mean(axis=1)
    if metric == "std":
        return amp.std(axis=0)
    if metric == "raw":
        return amp.var(axis=0)
    raise ValueError(f"未知的 metric: {metric}")


def segment_energy(amp, metric="delta", seg_sec=2.0, fps=106.0):
    """把整段切成若干块，逐块算运动能量的中位数。

    用中位数而不是均值 —— 偶发的大幅跳变(例如有人走过)不应影响判定。
    """
    e = motion_energy(amp, metric)
    seg_len = max(int(seg_sec * fps), 1)
    if len(e) < seg_len:
        return np.array([np.median(e)]) if len(e) else np.array([0.0])
    n = len(e) // seg_len
    return np.median(e[:n * seg_len].reshape(n, seg_len), axis=1)


# ----------------------------------------------------------------------
# 分析
# ----------------------------------------------------------------------
def analyze_file(path, metric="delta", seg_sec=2.0, fps=106.0):
    amp, rssi = load_esp32_csv(path)
    seg = segment_energy(amp, metric, seg_sec, fps)
    return {
        "file": os.path.basename(path),
        "path": path,
        "label": infer_label(path),
        "frames": int(amp.shape[0]),
        "nsub": int(amp.shape[1]),
        "median_energy": float(np.median(seg)),
        "mean_energy": float(seg.mean()),
        "energy_segments": [float(x) for x in seg],
        "amp_median": float(np.median(amp)),
        "amp_std": float(amp.std()),
        "rssi_median": float(np.median(rssi)),
    }


def collect_files(data_dir, exts=(".csv", ".txt", ".log")):
    out = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if fn.lower().endswith(exts):
                out.append(os.path.join(root, fn))
    return sorted(out)


def group_by_label(results):
    groups = defaultdict(list)
    for r in results:
        groups[r["label"]].append(r)
    return groups


def main():
    ap = argparse.ArgumentParser(description="ESP32 动作响应可行性验证")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--file", action="append", default=[], help="指定单个文件，可重复")
    ap.add_argument("--group", action="append", default=[],
                    help="手动分组，格式 类别:文件1,文件2")
    ap.add_argument("--metric", choices=["delta", "std", "raw"], default="delta")
    ap.add_argument("--seg-sec", type=float, default=2.0, help="分段长度(秒)")
    ap.add_argument("--fps", type=float, default=106.0, help="采样率(帧/秒)")
    ap.add_argument("--threshold", type=float, default=2.0, help="判据倍数")
    ap.add_argument("--out", default="", help="结果写入 json")
    args = ap.parse_args()

    results = []

    for spec in args.group:
        label, _, files = spec.partition(":")
        for f in files.split(","):
            f = f.strip()
            if not f:
                continue
            r = analyze_file(f, args.metric, args.seg_sec, args.fps)
            r["label"] = label
            results.append(r)

    for f in args.file:
        results.append(analyze_file(f, args.metric, args.seg_sec, args.fps))

    if args.data_dir:
        files = collect_files(args.data_dir)
        if not files:
            print(f"[warn] 目录里没找到 CSV: {args.data_dir}")
        for f in files:
            try:
                results.append(analyze_file(f, args.metric, args.seg_sec, args.fps))
            except Exception as e:
                print(f"[skip] {os.path.basename(f)}: {e}")

    if not results:
        print("没有可分析的数据。用 --data-dir 或 --file 指定输入。")
        return

    # ---------------- 输出 ----------------
    print("=" * 78)
    print(f"  ESP32 动作响应可行性验证   metric={args.metric}  分段={args.seg_sec}s")
    print("=" * 78)
    print(f"{'文件':<34} {'类别':<10} {'帧数':>7} {'中位能量':>11} {'幅度中位':>10} {'幅度标准差':>11}")
    print("-" * 78)
    for r in results:
        print(f"{r['file'][:33]:<34} {r['label']:<10} {r['frames']:>7} "
              f"{r['median_energy']:>11.5f} {r['amp_median']:>10.4f} {r['amp_std']:>11.4f}")

    groups = group_by_label(results)
    print("\n" + "-" * 78)
    print("  按类别汇总")
    print("-" * 78)
    print(f"{'类别':<12} {'文件数':>6} {'能量中位数':>12} {'能量均值':>12}")
    for label, rs in sorted(groups.items()):
        med = float(np.median([x["median_energy"] for x in rs]))
        mean = float(np.mean([x["median_energy"] for x in rs]))
        print(f"{label:<12} {len(rs):>6} {med:>12.5f} {mean:>12.5f}")

    # ---------------- 判定 ----------------
    print("\n" + "=" * 78)
    print("  判定")
    print("=" * 78)

    verdict = None
    if "static" in groups and "wave" in groups:
        static_med = float(np.median([x["median_energy"] for x in groups["static"]]))
        wave_med = float(np.median([x["median_energy"] for x in groups["wave"]]))
        if static_med <= 0:
            print("  静止组能量为 0，无法计算比值。请检查数据或换 metric。")
        else:
            ratio = wave_med / static_med
            ok = ratio >= args.threshold
            verdict = {"ratio": ratio, "passed": ok, "threshold": args.threshold}
            print(f"  静止中位能量 = {static_med:.5f}")
            print(f"  挥手中位能量 = {wave_med:.5f}")
            print(f"  比值 = {ratio:.2f} 倍   (判据: >= {args.threshold:.1f} 倍)")
            print()
            if ok:
                print(f"  [通过] 路线 A 继续 —— ESP32 CSI 对人体动作有足够响应")
            else:
                print(f"  [未通过] 换动作或换站位后重试；")
                print(f"          当前比值 {ratio:.2f} 低于判据 {args.threshold:.1f}")
    else:
        have = ", ".join(sorted(groups.keys()))
        print(f"  需要同时有 'static' 和 'wave' 两组才能判定。当前类别: {have}")
        print("  (文件名里含 wave/swing/hand -> wave; 含 static/still/idle/stand -> static)")
        print("  也可以用 --group 手动指定: --group 静止:a.csv,b.csv --group 挥手:c.csv")

    # ---------------- 落盘 ----------------
    out = args.out or "feasibility_result.json"
    payload = {"metric": args.metric, "results": results, "verdict": verdict}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n结果已写入: {out}")


if __name__ == "__main__":
    main()
