"""采集质量自查 —— 判断这批 CSI 数据能不能用

采集完一批数据后跑这个脚本, 几分钟给出结论。

用法
----
    # 检查整个目录 (会自动跳过残缺文件)
    python check_signal_quality.py --data-dir D:/WiFi-CSI/usb_camera

    # 指定文件
    python check_signal_quality.py --file a.npz --file b.npz

    # 含废弃目录
    python check_signal_quality.py --data-dir D:/WiFi-CSI/usb_camera --include-deprecated

判据 (来自实测)
--------------
现有数据 (实验室环境) 的实测值:
    动作/静止 能量比 = 1.025      -> 不合格
    动作文件与运动量相关性 = +0.087 -> 不合格
    静止文件与运动量相关性 = +0.236 -> 比动作文件还高, 说明 CSI 没在跟着人动

合格线:
    动作/静止 能量比     >= 1.30
    动作文件相关性        >= 0.30
    动作文件相关性 > 静止文件相关性

退出码: 0 = 合格, 1 = 不合格
"""
import os
import sys
import glob
import json
import argparse
import re

import numpy as np

BOARD_WIDTH = 80
REAL_SUBS = 64
N_BOARDS = 3

RATIO_MIN = 1.30
CORR_MIN = 0.30


def canon(fn):
    """文件名 -> 动作名"""
    s = re.sub(r"^\d+", "", os.path.splitext(fn)[0])
    for k, v in [("前后走", "walk_fwd"), ("左右走", "walk_side"), ("前后", "walk_fwd"),
                 ("左右", "walk_side"), ("右前抬", "hand_rf"), ("左前抬", "hand_lf"),
                 ("右侧抬", "hand_right"), ("左侧抬", "hand_left"),
                 ("抬双手", "both_hands"), ("双手举", "both_hands"), ("弯腰", "bend"),
                 ("转身", "turn"), ("坐站", "sit_stand"), ("蹲站", "squat_stand"),
                 ("躺下", "lie_down"), ("静止", "still")]:
        if k in s:
            return v
    return None


def bouts(a):
    """bout 起始秒 (正向)。

    ⚠️ 采集协议说的"25s 开始做"是**从文件结尾往回数** (30 秒文件,
    距结束 25 秒 = 第 5 秒)。实测所有文件的活跃段都落在第 5/15/25 秒。
    走动/躺下 2 个 bout, 其余 3 个。
    """
    if a in ("walk_fwd", "walk_side", "lie_down"):
        return [5.0, 15.0]
    return [5.0, 15.0, 25.0]


def bout_len(a, bs):
    """bout 时长 (秒)。实测平均 3.28 秒。"""
    return 4.0


def analyze(path):
    """一个文件 -> (能量比, 能量与运动量的相关性, 相对波动)"""
    d = np.load(path, allow_pickle=True)
    if "csi" not in d or "kps" not in d:
        return None
    csi = np.asarray(d["csi"], dtype=np.float64)
    kp = d["kps"]
    ts = d["ts"].astype(np.float64)
    T = min(len(csi), len(kp), len(ts))
    csi, kp, ts = csi[:T], kp[:T], ts[:T]
    t = ts - ts[0]
    dur = float(t[-1])
    if dur <= 0 or len(csi) < 50:
        return None

    # CSI 能量 (逐帧)
    e = np.abs(np.diff(csi, axis=0)).mean(axis=1)
    te = t[:len(e)]
    # 关键点运动量 (逐帧)
    step = np.linalg.norm(np.diff(kp, axis=0, prepend=kp[:1]), axis=2).mean(axis=1)
    ts_ = t[:len(step)]

    # 1 秒桶
    ec, ek = [], []
    for i in range(int(dur)):
        m = (te >= i) & (te < i + 1)
        ms = (ts_ >= i) & (ts_ < i + 1)
        if m.sum() < 4 or ms.sum() < 2:
            continue
        ec.append(e[m].mean())
        ek.append(step[ms].mean())
    if len(ec) < 5:
        return None
    ec = np.array(ec)
    ek = np.array(ek)
    if ek.std() < 1e-12 or ec.std() < 1e-9:
        return None

    corr = float(np.corrcoef(ec, ek)[0, 1])
    rel = float(csi.std() / (np.abs(csi).mean() + 1e-9))

    # 动作段 vs 静止段 的能量比 (用 bout 协议)
    a = canon(os.path.basename(path))
    act_vals, rest_vals = [], []
    if a:
        for b in bouts(a):
            m = (te >= b) & (te < b + bout_len(a, b))
            if m.sum() > 3:
                act_vals.append(float(e[m].mean()))
        m = te < bouts(a)[0] - 1
        if m.sum() > 3:
            rest_vals.append(float(e[m].mean()))
    ratio = (np.mean(act_vals) / np.mean(rest_vals)) if (act_vals and rest_vals) else float("nan")

    return {"file": os.path.basename(path), "action": a, "corr": corr,
            "ratio": ratio, "rel": rel, "n": len(csi)}


def main():
    ap = argparse.ArgumentParser(description="采集质量自查")
    ap.add_argument("--data-dir", default=r"D:\WiFi-CSI\usb_camera")
    ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--include-deprecated", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    files = list(args.file)
    if not files:
        if not os.path.isdir(args.data_dir):
            sys.exit("目录不存在: %s" % args.data_dir)
        files = sorted(glob.glob(os.path.join(args.data_dir, "*.npz")))
        if args.include_deprecated:
            dep = os.path.join(args.data_dir, "usb_废弃")
            if os.path.isdir(dep):
                files += sorted(glob.glob(os.path.join(dep, "1*.npz")))
    if not files:
        sys.exit("没找到 npz 文件")

    print("=" * 68)
    print("采集质量自查")
    print("=" * 68)
    print("文件数 %d\n" % len(files))

    rows = []
    for p in files:
        if not os.path.isfile(p):
            continue
        try:
            r = analyze(p)
        except Exception as e:
            print("  [skip] %s: %s" % (os.path.basename(p), e))
            continue
        if r is None:
            print("  [skip] %s (数据不足或无 kps)" % os.path.basename(p))
            continue
        rows.append(r)

    if not rows:
        sys.exit("没有可分析的文件")

    # 动作文件的平均相关性
    act_rows = [r for r in rows if r["action"] and r["action"] != "still"]
    still_rows = [r for r in rows if r["action"] == "still"]

    print("%-24s %-12s %8s %8s %9s" % ("文件", "动作", "相关性", "能量比", "相对波动"))
    print("-" * 68)
    for r in rows:
        ratio_s = "%.3f" % r["ratio"] if r["ratio"] == r["ratio"] else "  -  "
        print("%-24s %-12s %8.3f %8s %9.3f"
              % (r["file"][:22], r["action"] or "?", r["corr"], ratio_s, r["rel"]))
    print("-" * 68)
    print()

    corr_act = float(np.mean([r["corr"] for r in act_rows])) if act_rows else float("nan")
    corr_still = float(np.mean([r["corr"] for r in still_rows])) if still_rows else float("nan")
    ratios = [r["ratio"] for r in act_rows if r["ratio"] == r["ratio"]]
    ratio_mean = float(np.mean(ratios)) if ratios else float("nan")

    print("=== 汇总 ===")
    print("  动作文件与运动量的相关性 : %+.3f   (合格线 >= %.2f)" % (corr_act, CORR_MIN))
    print("  静止文件与运动量的相关性 : %+.3f   (应该明显低于动作文件)" % corr_still)
    print("  动作/静止 能量比        : %.3f   (合格线 >= %.2f)" % (ratio_mean, RATIO_MIN))
    print()

    ok_corr = corr_act >= CORR_MIN
    ok_ratio = ratio_mean >= RATIO_MIN
    ok_order = corr_act > corr_still

    print("=== 判定 ===")
    checks = [("动作文件相关性 >= %.2f" % CORR_MIN, ok_corr),
              ("动作/静止能量比 >= %.2f" % RATIO_MIN, ok_ratio),
              ("动作文件相关性 > 静止文件", ok_order)]
    for name, ok in checks:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))

    passed = ok_corr and ok_ratio and ok_order
    if passed:
        print("\n  结论: 合格 —— 这批数据可以用, 继续按这个场地采完剩下的")
    else:
        print("\n  结论: 不合格 —— 换场地重采, 不要继续采完浪费时间")
        print("  优先排查:")
        if not ok_ratio:
            print("    - 能量比太低: 场地还有金属杂物? 三板同高了吗? 板距拉开了吗?")
            print("    - 动作幅度够吗? 手臂要伸直、动作要持续做")
        if not ok_corr:
            print("    - CSI 几乎看不到人体运动: 换到完全空旷的房间, 路由器远离板子")
        if not ok_order:
            print("    - 静止文件的相关性反而更高: 静止时人在动, 重录静止段")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"files": rows, "corr_action": corr_act,
                       "corr_still": corr_still, "ratio": ratio_mean,
                       "passed": bool(passed)}, f, indent=2, ensure_ascii=False)
        print("\n  已写入 %s" % args.out)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
