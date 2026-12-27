"""CSI 差分能量曲线 vs 真值姿态运动曲线 —— 验证"识别姿态变化趋势"是否可行。

问题
----
老师的要求是"识别出它整个姿态变化的趋势"。动作分类输出的是**离散类别**,
丢掉了连续量(动了多少、什么时候动、动得多快)。所以要回答:

    CSI 里到底有没有携带"姿态变化趋势"这个连续信息?
    如果连最直接的 CSI 动态量 (一阶差分能量) 都跟姿态运动曲线对不上,
    那分类再准也证明不了"识别趋势"这件事。

三条硬判据 (避免自欺)
--------------------
    J1 峰值对齐: 差分能量曲线的峰值时刻 vs 姿态运动曲线峰值时刻,
                  时间差中位数 < 0.5s
    J2 相关性:    两条曲线 (归一化后) 的皮尔逊相关, 显著 > 0
    J3 时间打乱对照: 把 CSI 帧序打乱后重算能量曲线, 相关性应掉到 ~0
                      (打乱保留边际分布, 所以这是"时间结构"的检验)
    J4 信噪比:    动作段能量 / 静止段能量 > 1.5

真值参照
--------
姿态运动量用 OpenPose 关键点算 (BODY_25[:15]):
    m(t) = 平均相邻帧关节点位移 / 躯干长 (去掉站位尺度影响)
躯干长 = |kps[2] - kps[12]|  (Neck - MidHip), 与官方 PCK@20 口径一致。

数据
----
D:\\WiFi-CSI\\cv_csi\\tata  (已按动作切好的段, 每段 3 个子动作或整段单动作)
"""
import argparse
import collections
import glob
import json
import os
import os.path as osp

import numpy as np

DATA = r"D:\WiFi-CSI\cv_csi\tata"
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "left_lift": "左抬手",
      "right_lift": "右抬手", "left_turn": "左转身", "right_turn": "右转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


# ----------------------------------------------------------------------
def smooth(x, k=5):
    """移动平均 (k 帧)。20fps 下 k=5 -> 0.25s 平滑, 压掉单帧抖动。"""
    if k <= 1 or len(x) < k:
        return x
    ker = np.ones(k) / k
    return np.convolve(x, ker, mode="same")


def norm01(x):
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def csi_energy(log, mode="absdiff"):
    """(T,192) log 幅值 -> (T-1,) 动态能量曲线。"""
    d = np.diff(log, axis=0)
    if mode == "absdiff":
        return np.abs(d).mean(axis=1)
    if mode == "rms":
        return np.sqrt((d ** 2).mean(axis=1))
    if mode == "std":
        return d.std(axis=1)
    raise ValueError(mode)


def pose_motion(kps, vis):
    """(T,15,2),(T,15) -> (T-1,) 归一化姿态运动量。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1)
    torso = np.maximum(torso, 1e-6)
    num = np.sum(np.where(adj, step, 0.0), axis=1)
    den = np.maximum(adj.sum(axis=1), 1) * torso[1:]
    return num / den


def stationary_mask(motion_s, ratio=.35):
    """用运动量的低分位当阈值, 标出"基本不动"的帧段。"""
    thr = np.percentile(motion_s, 60) * 1.0
    lo = np.percentile(motion_s, 15)
    thr = lo + ratio * (thr - lo)
    return motion_s <= thr


# ----------------------------------------------------------------------
def analyse(path, mode="absdiff"):
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], np.float64)
    ts = np.asarray(z["ts"], np.float64)
    kps = np.asarray(z["kps"], np.float64)
    vis = np.asarray(z["vis"], np.float64)
    n = min(len(csi), len(ts), len(kps), len(vis))
    if n < 30 or csi.shape[1] != 192:
        return None
    csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
    if not np.isfinite(csi).all() or not np.isfinite(kps).all():
        return None

    log = np.log1p(np.maximum(csi, 0))
    t = ts[1:] - ts[0]

    e = smooth(csi_energy(log, mode))
    m = smooth(pose_motion(kps, vis))
    mm = min(len(e), len(m))
    e, m, t = e[:mm], m[:mm], t[:mm]

    rng = np.random.default_rng(0)
    log_sh = log[rng.permutation(len(log))]
    e_sh = smooth(csi_energy(log_sh, mode))[:mm]

    sta = stationary_mask(m)
    act = ~sta
    snr = float(e[act].mean() / max(e[sta].mean(), 1e-9)) if sta.any() and act.any() else 0.0

    ipk = int(np.argmax(e))
    mpk = int(np.argmax(m))
    return dict(
        file=osp.basename(path),
        action=osp.basename(osp.dirname(path)),
        subject=int(osp.basename(path)[0]),
        dur=float(ts[-1] - ts[0]),
        n=mm,
        r=pearson(norm01(e), norm01(m)),
        r_shuffle=pearson(norm01(e_sh), norm01(m)),
        peak_lag=float(abs(t[ipk] - t[mpk])),
        snr=snr,
        e=e, m=m, t=t, sta=sta,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--mode", default="absdiff",
                    choices=["absdiff", "rms", "std"])
    ap.add_argument("--out", default=r"D:\WiFi-CSI\results\diff_trend")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(osp.join(args.data, "*", "*.npz")))
    rows = []
    for p in files:
        try:
            r = analyse(p, args.mode)
        except Exception as e:
            print("  !! %s: %s" % (osp.basename(p), e))
            continue
        if r:
            rows.append(r)

    if not rows:
        print("没有可用数据")
        return

    print("=" * 78)
    print("CSI 差分能量曲线 vs 真值姿态运动曲线   (mode=%s, %d 个文件)"
          % (args.mode, len(rows)))
    print("=" * 78)
    rs = np.array([r["r"] for r in rows])
    rs_sh = np.array([r["r_shuffle"] for r in rows])
    lags = np.array([r["peak_lag"] for r in rows])
    snrs = np.array([r["snr"] for r in rows])
    print("J1 峰值对齐    峰值时间差中位数 %.3fs   (<0.5s 达标: %s)"
          % (np.median(lags), "PASS" if np.median(lags) < .5 else "FAIL"))
    print("   分布: 中位 %.3f | 25%% %.3f | 75%% %.3f | <0.5s 占比 %.0f%%"
          % (np.median(lags), np.percentile(lags, 25), np.percentile(lags, 75),
             100 * (lags < .5).mean()))
    print("J2 相关性      皮尔逊 r 中位数 %.3f   (>0.2 达标: %s)"
          % (np.median(rs), "PASS" if np.median(rs) > .2 else "FAIL"))
    print("   分布: 中位 %.3f | 25%% %.3f | 75%% %.3f | r>0.3 占比 %.0f%%"
          % (np.median(rs), np.percentile(rs, 25), np.percentile(rs, 75),
             100 * (rs > .3).mean()))
    print("J3 打乱对照    打乱帧序后 r 中位数 %.3f  (应接近 0, 越接近越说明"
          "趋势来自时间结构)" % np.median(rs_sh))
    print("J4 信噪比      动作段/静止段能量 中位数 %.2f   (>1.5 达标: %s)"
          % (np.median(snrs), "PASS" if np.median(snrs) > 1.5 else "FAIL"))

    print("\n逐动作 (中位数):")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["action"]].append(r)
    print("  %-20s %5s %8s %8s %8s" % ("动作", "文件数", "r", "r_打乱", "峰值差"))
    for a in sorted(by):
        g = by[a]
        print("  %-20s %5d %8.3f %8.3f %8.3f"
              % (CN.get(a, a), len(g), np.median([x["r"] for x in g]),
                 np.median([x["r_shuffle"] for x in g]),
                 np.median([x["peak_lag"] for x in g])))

    with open(osp.join(args.out, "trend_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(mode=args.mode, n_files=len(rows),
                       r_median=float(np.median(rs)),
                       r_shuffle_median=float(np.median(rs_sh)),
                       peak_lag_median=float(np.median(lags)),
                       snr_median=float(np.median(snrs)),
                       per_action={a: dict(n=len(g),
                                           r=float(np.median([x["r"] for x in g])),
                                           r_shuffle=float(np.median([x["r_shuffle"] for x in g])),
                                           lag=float(np.median([x["peak_lag"] for x in g])))
                                   for a, g in by.items()}), f,
                  ensure_ascii=False, indent=2)

    # 存曲线数据供画图
    np.savez_compressed(osp.join(args.out, "curves.npz"),
                        **{("%s|%s" % (r["action"], r["file"])): np.stack([r["t"], r["e"], r["m"]])
                           for r in rows})
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
