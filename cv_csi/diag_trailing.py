#!/usr/bin/env python3
"""诊断 2: 尾部窗口长度 (即 TCN 感受野) 的影响。

上一轮诊断的关键发现:
    W=2s 时, native 的 diffstd 相关 +0.468 vs 20fps +0.201 (Δ+0.267)
    -> 原生帧率的**时序变化量**确实携带更多姿态信息

但模型 (time_mode='last') 只用 TCN **最后一个位置**的输出。
因果 TCN 在最后一个位置只能看到 **感受野 31 帧**:
    20fps  : 31 x 50ms = 1550ms (覆盖整个 2s 窗口)
    native : 31 x 3.65ms = 113ms  (只覆盖 2s 窗口的 5.6%)

所以即使窗口里有 550 帧的高分辨率信息, 模型也只用到最后 113ms。

本诊断直接测: 固定窗口 2s, 只用**尾部 L 帧**算特征, L 从 8 扫到全窗口,
看相关性怎么随 L 变化。
  * 若 L 越大相关性越高 -> 需要加深 TCN (加 dilation) 才能吃到 native 的红利
  * 若 L=31 就饱和 -> 说明 113ms 已够, 那 C3 值得直接跑

同时对相位特征做同样的扫描, 回答"相位有没有用"。
"""
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, fit_preprocessing

np.set_printoptions(precision=4, suppress=True)

WINDOW = 2.0


def build_windows(recs, window_sec, stride_sec):
    out = []
    for r in recs:
        ts = r['ts']
        lts = r['label_ts']
        mask_lab = r['mask_lab']
        lt0 = float(lts[0])
        for ba, bb in r['bouts']:
            a0, b0 = ba + lt0, bb + lt0
            k = 0
            while True:
                a = a0 + k * stride_sec
                b = a + window_sec
                if b > b0 + 1e-9:
                    break
                k += 1
                i0 = int(np.searchsorted(ts, a, side="left"))
                i1 = int(np.searchsorted(ts, b, side="right")) - 1
                if i1 - i0 + 1 < 4:
                    continue
                jl = int(np.clip(np.searchsorted(lts, b, side="right") - 1,
                                 0, len(lts) - 1))
                if not mask_lab[jl].any():
                    continue
                out.append((r, i0, i1, jl))
    return out


def best_corr(F, devs):
    """192 维特征与标量 dev 的最大 |r|。"""
    cs = []
    for d in range(F.shape[1]):
        m = np.isfinite(F[:, d]) & np.isfinite(devs)
        if m.sum() < 20 or F[m, d].std() < 1e-12 or devs[m].std() < 1e-12:
            continue
        cs.append(abs(np.corrcoef(F[m, d], devs[m])[0, 1]))
    return float(max(cs)) if cs else float('nan')


print("=" * 104)
print("诊断: 固定 2s 窗口, 只用尾部 L 帧 (L = TCN 感受野) -> 与姿态偏离的相关性")
print("=" * 104)

# L 的候选: 帧数 (native) 与物理时长 (20fps) 对齐
L_FRAMES_NATIVE = [8, 15, 31, 55, 110, 220, 550]
L_FRAMES_20FPS = [8, 15, 31]

cache = {}
for source in ("20fps", "native"):
    recs = load_records(source=source, feature="mag_phase")
    tr, va, te = split_scheme_b(recs)
    cache[source] = (tr, fit_preprocessing(tr))

for source in ("20fps", "native"):
    tr, prep = cache[source]
    wins = build_windows(tr, WINDOW, 0.5)
    mean_pose = prep['mean_pose']
    devs = []
    for r, i0, i1, jl in wins:
        kp = r['kps_lab'][jl]
        mk = r['mask_lab'][jl]
        dev = np.linalg.norm(kp - mean_pose, axis=-1)
        devs.append(np.where(mk, dev, np.nan).max())
    devs = np.array(devs)
    fps = tr[0]['fps']
    Ls = L_FRAMES_NATIVE if source == "native" else L_FRAMES_20FPS
    print("\n--- 源=%s  (窗口 %d 个, 帧间隔 %.2f ms)" % (
        source, len(wins), 1000.0 / fps))
    print("  %-6s %-12s %-12s %-12s %-12s" % (
        "L帧", "物理时长", "幅度last", "幅度diffstd", "相位diffstd"))
    for L in Ls:
        f_last, f_dstd, f_pdstd = [], [], []
        for r, i0, i1, jl in wins:
            seg = r['X'][i0:i1 + 1]
            tail = seg[-L:]
            f_last.append(tail[-1][:192])
            d = np.diff(tail, axis=0)
            f_dstd.append(d.std(axis=0)[:192] if len(d) > 1 else np.zeros(192))
            f_pdstd.append(d.std(axis=0)[192:] if len(d) > 1 else np.zeros(192))
        c1 = best_corr(np.array(f_last), devs)
        c2 = best_corr(np.array(f_dstd), devs)
        c3 = best_corr(np.array(f_pdstd), devs)
        print("  %-6d %-12s %-12.4f %-12.4f %-12.4f" % (
            L, "%.0f ms" % (L * 1000.0 / fps), c1, c2, c3))

print("\n" + "=" * 104)
print("结论解读")
print("=" * 104)
print("""  * "幅度diffstd" = 尾部 L 帧内, 逐帧差分的标准差 —— 这正是 TCN 能学到的东西
  * L 越大若相关性越高, 说明需要加深 TCN (增加 dilation 层数) 才能吃到 native 的红利
  * 相位diffstd 若是 0 或 NaN, 说明该目录下 phase 特征无方差 (需单独查)
""")
