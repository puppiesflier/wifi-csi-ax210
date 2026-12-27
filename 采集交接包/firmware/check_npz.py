"""ESP32 采集数据体检工具 —— 采完自己先跑一遍，不用等对方判。

用法
----
    python check_npz.py                        # 检查默认目录
    python check_npz.py <目录路径>              # 检查指定目录
    python check_npz.py <某个文件.npz>           # 检查单个文件

判定标准
--------
    PASS  全部达标，可以直接用于训练
    FAIL  有不达标项，**建议重录**

不达标的原因分三类，脚本会写清楚:
    CSI 假数据   唯一帧比例低 / 逐帧变化量为 0  -> 固件版本不对（Arduino 版占位数据）
    帧数不足     切不出足够训练窗口
    标定偏差     躯干尺度不在 0.218 附近 -> 采集时机位动了，或标定没完成
    下半身不可见 腿部可见度低 -> 摄像头没拍到脚踝，6/15 个关键点是瞎猜的

为什么需要这个
--------------
这些问题**在采集界面上完全看不出来**: 帧率正常、运动能量正常、
训练 loss 也能收敛。但拉出来体检才能发现数据其实是废的。

交接包现有的 6 个 npz 全部不合格, 可以拿它们对照着看输出格式。
"""
import glob
import json
import os
import sys

import numpy as np

# ============================== 判定阈值 ==============================
TORSO_ANCHOR = 0.218      # 躯干尺度锚点 (kp2 <-> kp12)
TORSO_TOL = 0.02         # 躯干尺度容差
MIN_FRAMES = 300          # 最少帧数 (切窗口要 T>=300 才有意义)
FPS_MIN, FPS_MAX = 15.0, 35.0
VIS_LEG_MIN = 0.40        # 腿部可见度下限
VIS_UP_MIN = 0.60        # 上身可见度下限
UNIQ_RATIO_MIN = 0.95    # 唯一帧比例下限 (假数据会是 1/N)
CHANGE_MIN = 0.5         # 逐帧平均变化量下限 (假数据是 0.000)

# 关节分组 (BODY_25 前 15 个)
LEG_KP = [9, 10, 11, 12, 13, 14]          # RHip RKnee RAnk LHip LKnee LAnk
UP_KP = [1, 2, 3, 5, 6, 8]                # Neck RSh RElbow LSh LElbow MidHip


def check_one(path):
    """体检单个 npz, 返回 (verdict, rows, reasons)。"""
    reasons = []
    try:
        d = np.load(path, allow_pickle=True)
    except Exception as e:
        return "FAIL", [], ["文件读不出来: %s" % e]

    if "csi" not in d or "kps" not in d:
        return "FAIL", [], ["不是采集产出的 npz (缺 csi 或 kps)"]

    csi = np.asarray(d["csi"], dtype=np.float32)
    ts = np.asarray(d["ts"], dtype=np.float64)
    kps = np.asarray(d["kps"], dtype=np.float32)
    vis = np.asarray(d["vis"], dtype=np.float32) if "vis" in d else None

    T = min(len(csi), len(ts), len(kps))
    if T < 30:
        return "FAIL", [], ["只有 %d 帧, 太短" % T]

    csi, ts, kps = csi[:T], ts[:T], kps[:T]
    if vis is not None:
        vis = vis[:T]

    span = float(ts[-1] - ts[0])
    fps = (T - 1) / span if span > 0 else 0.0

    # 躯干尺度 (PCK 的归一化除数用的就是这一项)
    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=1)
    torso_med = float(np.nanmedian(torso)) if len(torso) else 0.0
    torso_ok = abs(torso_med - TORSO_ANCHOR) < TORSO_TOL

    # 可见度
    if vis is not None and vis.size:
        vis_up = float(vis[:, UP_KP].mean())
        vis_leg = float(vis[:, LEG_KP].mean())
    else:
        vis_up = vis_leg = float("nan")

    # CSI 是否在变
    uniq = len(np.unique(csi, axis=0))
    uniq_ratio = uniq / len(csi)
    change = float(np.abs(np.diff(csi, axis=0)).mean()) if len(csi) > 1 else 0.0

    # ---- 逐项判定 ----
    if uniq_ratio < UNIQ_RATIO_MIN:
        reasons.append(
            "CSI 假数据 (唯一帧 %d/%d, 逐帧变化 %.3f) -> 固件版本不对, "
            "Arduino 版发的是等差占位数据, 跑 check_firmware.py 确认"
            % (uniq, len(csi), change))
    if T < MIN_FRAMES:
        reasons.append("帧数不足 (%d < %d) -> 切不出足够训练窗口" % (T, MIN_FRAMES))
    if not (FPS_MIN <= fps <= FPS_MAX):
        reasons.append("帧率 %.1f fps 不在 %g~%g -> 三板可能没对齐上" % (fps, FPS_MIN, FPS_MAX))
    if not torso_ok:
        reasons.append(
            "躯干标定偏差 (%.3f, 应为 %.3f±%.2f) -> 采集时机位动了, 或标定没完成"
            % (torso_med, TORSO_ANCHOR, TORSO_TOL))
    if vis_leg == vis_leg and vis_leg < VIS_LEG_MIN:
        reasons.append(
            "下半身不可见 (腿部 %.0f%% < %d%%) -> 摄像头没拍到脚踝, "
            "6/15 个关键点是瞎猜的; 请用手机竖屏固定好, 让全身入镜"
            % (vis_leg * 100, VIS_LEG_MIN * 100))
    if vis_up == vis_up and vis_up < VIS_UP_MIN:
        reasons.append("上身不可见 (%.0f%% < %d%%)" % (vis_up * 100, VIS_UP_MIN * 100))

    rows = [
        ("帧数", "%d" % T),
        ("时长", "%.1f s" % span),
        ("帧率", "%.1f fps" % fps),
        ("躯干尺度中位", "%.3f %s" % (torso_med, "OK" if torso_ok else "<-- 偏差")),
        ("上身可见度", ("%.0f%%" % (vis_up * 100)) if vis_up == vis_up else "n/a"),
        ("腿部可见度", ("%.0f%%" % (vis_leg * 100)) if vis_leg == vis_leg else "n/a"),
        ("唯一帧", "%d/%d (%.0f%%)" % (uniq, len(csi), uniq_ratio * 100)),
        ("逐帧变化量", "%.3f" % change),
    ]

    # 附带读出 meta 里的对齐信息 (如果采的时候有记录)
    if "meta" in d.files:
        try:
            meta = json.loads(str(d["meta"][0]))
            if "clock_skew_ms" in meta:
                rows.append(("时钟偏移", "%+.1f ms" % (meta.get("clock_offset", 0) * 1000)))
                rows.append(("对齐残差", "±%.1f ms" % meta["clock_skew_ms"]))
        except Exception:
            pass

    return ("FAIL" if reasons else "PASS"), rows, reasons


def main():
    args = sys.argv[1:]
    if not args:
        # 默认找交接包旁边的 data/cv, 找不到就找当前目录下的 data/cv
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in [os.path.join(here, "..", "data", "cv"),
                     os.path.join(os.getcwd(), "data", "cv"),
                     here]:
            cand = os.path.abspath(cand)
            if os.path.isdir(cand) and glob.glob(os.path.join(cand, "*.npz")):
                args = [cand]
                break
        if not args:
            print("用法: python check_npz.py <npz文件或目录>")
            print("      不带参数时自动找 ./data/cv 目录")
            return 2

    target = args[0]
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.npz")))
    else:
        files = [target]

    if not files:
        print("没找到 npz 文件: %s" % target)
        return 2

    print("=" * 72)
    print("ESP32 采集数据体检")
    print("=" * 72)

    n_pass = 0
    all_reasons = []
    for p in files:
        verdict, rows, reasons = check_one(p)
        name = os.path.basename(p)
        print()
        print("[%s] %s" % (verdict, name))
        for k, v in rows:
            print("       %-14s %s" % (k, v))
        if reasons:
            print("       --- 不合格原因 ---")
            for r in reasons:
                print("       * %s" % r)
                all_reasons.append((name, r))
        else:
            n_pass += 1

    print()
    print("=" * 72)
    print("合计 %d 个文件, 通过 %d 个" % (len(files), n_pass))
    if all_reasons:
        print()
        print("需要重录的文件:")
        for name, r in all_reasons:
            print("  - %s: %s" % (name, r.split(" -> ")[0]))
    else:
        print("全部达标, 可以直接用于训练。")
    print("=" * 72)
    return 0 if n_pass == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
