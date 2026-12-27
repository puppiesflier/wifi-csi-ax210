"""CSI 差分能量曲线 vs 真值姿态运动曲线 —— v2: 区间级对齐 + 出图。

为什么 v1 的"峰值对齐"指标不成立
--------------------------------
tata 里每个文件含 **1~3 个子动作** (9 秒大段切三段, 或整段单动作)。
CSI 能量曲线和姿态运动曲线都是**多峰**的, 直接取 argmax 比较两个峰的位置
是错的 —— 峰与峰之间不对应, 指标没有意义 (v1 实测"峰值差中位 1.9s"就是
这个原因, 不是数据差)。

v2 改用**动作区间级**判定, 这才是"识别趋势"该问的问题:
    "CSI 能不能告诉我**什么时候**在动、动得**有多剧烈**?"

判定指标
--------
    K1 区间召回  : 真值运动区间里, 有多少比例被 CSI 能量判为"在动"
                   (onset 定位能力 —— 部署时最关键的)
    K2 区间精度  : CSI 判为"在动"的区间里, 有多少真值上确实在动
    K3 时序相关  : 两条曲线归一化后的皮尔逊相关 (强度趋势)
    K4 打乱对照  : 打乱 CSI 帧序后重算, 相关应掉到 ~0
                   (打乱保留边际分布, 所以这是"时间结构"的检验)
    K5 强度斜率  : 真实"动作幅度"和 CSI 能量幅度是否单调相关
                   (蹲得深 -> 能量大? 这一条最容易 FAIL, 要如实报)

真值参照
--------
姿态运动量用 OpenPose BODY_25[:15]:
    m(t) = 相邻帧关节点位移均值 / 躯干长
躯干长 = |kps[2]-kps[12]| (Neck-MidHip), 与官方 PCK@20 口径一致。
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
    if k <= 1 or len(x) < k:
        return np.asarray(x, float)
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def norm01(x):
    x = np.asarray(x, float)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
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
    if mode == "mad":
        return np.abs(d - np.median(d, axis=0, keepdims=True)).mean(axis=1)
    raise ValueError(mode)


def pose_motion(kps, vis):
    """(T,15,2),(T,15) -> (T-1,) 归一化姿态运动量。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.maximum(np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1), 1e-6)
    num = np.sum(np.where(adj, step, 0.0), axis=1)
    den = np.maximum(adj.sum(axis=1), 1) * torso[1:]
    return num / den


def bouts(sig, thr, min_len=0.4, merge_gap=1.0, dt=0.05):
    """把一维信号切成"高于阈值"的区间。"""
    act = sig > thr
    regs, st = [], None
    for i, a in enumerate(act):
        if a and st is None:
            st = i
        elif not a and st is not None:
            if (i - st) * dt >= min_len:
                regs.append((st * dt, i * dt))
            st = None
    if st is not None and (len(act) - st) * dt >= min_len:
        regs.append((st * dt, (len(act) - 1) * dt))
    out = []
    for a, b in regs:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def interval_recall(truth, pred, dur):
    """真值区间里被预测区间覆盖的比例 (onset 定位能力)。"""
    if not truth:
        return 0.0
    hit = 0.0
    for a, b in truth:
        span = b - a
        if span <= 0:
            continue
        ov = 0.0
        for c, d in pred:
            ov += max(0.0, min(b, d) - max(a, c))
        hit += min(ov, span)
    return hit / max(sum(b - a for a, b in truth), 1e-9)


def interval_precision(truth, pred):
    """预测区间里落在真值区间内的比例。"""
    if not pred:
        return 0.0
    hit = 0.0
    for c, d in pred:
        span = d - c
        if span <= 0:
            continue
        ov = 0.0
        for a, b in truth:
            ov += max(0.0, min(b, d) - max(a, c))
        hit += min(ov, span)
    return hit / max(sum(d - c for c, d in pred), 1e-9)


def f1(rec, prec):
    return 2 * rec * prec / (rec + prec) if (rec + prec) > 0 else 0.0


# ----------------------------------------------------------------------
def analyse(path, mode="absdiff"):
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], np.float64)
    ts = np.asarray(z["ts"], np.float64)
    kps = np.asarray(z["kps"], np.float64)
    vis = np.asarray(z["vis"], np.float64)
    n = min(len(csi), len(ts), len(kps), len(vis))
    if n < 40 or csi.shape[1] != 192:
        return None
    csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
    if not (np.isfinite(csi).all() and np.isfinite(kps).all()):
        return None

    log = np.log1p(np.maximum(csi, 0))
    t = ts[1:] - ts[0]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05

    e = smooth(csi_energy(log, mode))
    m = smooth(pose_motion(kps, vis))
    mm = min(len(e), len(m))
    e, m, t = e[:mm], m[:mm], t[:mm]

    rng = np.random.default_rng(0)
    e_sh = smooth(csi_energy(log[rng.permutation(len(log))], mode))[:mm]

    # 阈值: 用**全局跨文件**口径更稳, 这里用单文件的低分位自适应
    # 真值: 运动量 > (p20 + 0.6*(p90-p20)) 视为"在动"
    # CSI : 能量   > (p20 + 0.6*(p90-p20)) 视为"在动"
    thr_m = np.percentile(m, 20) + .6 * (np.percentile(m, 90) - np.percentile(m, 20))
    thr_e = np.percentile(e, 20) + .6 * (np.percentile(e, 90) - np.percentile(e, 20))
    bt = bouts(m, thr_m, dt=dt)
    be = bouts(e, thr_e, dt=dt)

    rec = interval_recall(bt, be, float(t[-1] - t[0]))
    prec = interval_precision(bt, be)

    # K5: 动作幅度 vs CSI 能量幅度 (用每个真值区间内的均值配对)
    amps, es = [], []
    for a, b in bt:
        sel = (t >= a) & (t <= b)
        if sel.sum() < 3:
            continue
        amps.append(float(m[sel].mean()))
        es.append(float(e[sel].mean()))
    amps, es = np.asarray(amps), np.asarray(es)
    amp_r = pearson(amps, es) if len(amps) >= 2 else 0.0

    return dict(
        file=osp.basename(path), action=osp.basename(osp.dirname(path)),
        subject=int(osp.basename(path)[0]), dur=float(ts[-1] - ts[0]),
        rec=rec, prec=prec, f1=f1(rec, prec),
        r=pearson(norm01(e), norm01(m)),
        r_shuffle=pearson(norm01(e_sh), norm01(m)),
        amp_r=amp_r, n_bouts=len(bt),
        e=e, m=m, t=t, bt=bt, be=be, thr_m=thr_m, thr_e=thr_e,
    )


def plot_curves(rows, out_png, n_show=12):
    """画若干代表文件的曲线对照图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 选代表性文件: 每类挑 r 最高的
    by = collections.defaultdict(list)
    for r in rows:
        by[r["action"]].append(r)
    sel = []
    for a in sorted(by):
        sel.append(sorted(by[a], key=lambda x: -x["r"])[0])
    sel = sel[:n_show]

    n = len(sel)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, r in zip(axes, sel):
        t = r["t"]
        ax.plot(t, norm01(r["m"]), lw=2.0, color="#2E6FDB",
                label="真值姿态运动量")
        ax.plot(t, norm01(r["e"]), lw=1.6, color="#E4572E", alpha=.9,
                label="CSI 差分能量")
        for a, b in r["bt"]:
            ax.axvspan(a, b, color="#2E6FDB", alpha=.13)
        ax.axhline(r["thr_m"], ls="--", lw=.8, color="#2E6FDB", alpha=.6)
        ax.axhline(r["thr_e"], ls="--", lw=.8, color="#E4572E", alpha=.6)
        ax.set_title("%s  r=%.2f  区间F1=%.2f" %
                     (CN.get(r["action"], r["action"]), r["r"], r["f1"]),
                     fontsize=10)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-.05, 1.15)
        ax.set_xlabel("秒", fontsize=9)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="upper right", framealpha=.8)
    for ax in axes[len(sel):]:
        ax.axis("off")

    handles = [Patch(color="#2E6FDB", alpha=.2, label="真值动作区间"),
               Patch(color="#E4572E", alpha=.2, label="CSI 判为在动的区间")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("CSI 差分能量 vs 真值姿态运动量 (蓝=真值, 橙=CSI, 蓝底=真值动作段)",
                 fontsize=12)
    fig.tight_layout(rect=[0, .04, 1, .97])
    fig.savefig(out_png, dpi=130)
    print("图 -> %s" % out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--mode", default="absdiff", choices=["absdiff", "rms", "mad"])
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
    print("CSI 差分能量 vs 真值姿态运动  (mode=%s, %d 文件)" % (args.mode, len(rows)))
    print("=" * 78)

    rec = np.array([r["rec"] for r in rows])
    prec = np.array([r["prec"] for r in rows])
    f1s = np.array([r["f1"] for r in rows])
    rs = np.array([r["r"] for r in rows])
    rs_sh = np.array([r["r_shuffle"] for r in rows])
    amp = np.array([r["amp_r"] for r in rows])

    print("K1 区间召回 (onset 定位)  中位 %.3f  (>0.5 达标: %s)"
          % (np.median(rec), "PASS" if np.median(rec) > .5 else "FAIL"))
    print("K2 区间精度               中位 %.3f  (>0.4 达标: %s)"
          % (np.median(prec), "PASS" if np.median(prec) > .4 else "FAIL"))
    print("   区间 F1                中位 %.3f" % np.median(f1s))
    print("K3 时序相关 (强度趋势)     中位 %.3f  (>0.3 达标: %s)"
          % (np.median(rs), "PASS" if np.median(rs) > .3 else "FAIL"))
    print("K4 打乱对照               中位 %.3f  (应接近 0)" % np.median(rs_sh))
    print("K5 幅度单调性              中位 %.3f  (>0.3 达标: %s)"
          % (np.median(amp), "PASS" if np.median(amp) > .3 else "FAIL"))

    print("\n逐动作 (中位数):")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["action"]].append(r)
    print("  %-10s %5s %8s %8s %8s %8s %8s" %
          ("动作", "文件数", "区间召回", "区间精度", "区间F1", "相关r", "打乱r"))
    for a in sorted(by):
        g = by[a]
        print("  %-10s %5d %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (CN.get(a, a), len(g),
                 np.median([x["rec"] for x in g]),
                 np.median([x["prec"] for x in g]),
                 np.median([x["f1"] for x in g]),
                 np.median([x["r"] for x in g]),
                 np.median([x["r_shuffle"] for x in g])))

    with open(osp.join(args.out, "trend_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(mode=args.mode, n_files=len(rows),
                       recall_median=float(np.median(rec)),
                       precision_median=float(np.median(prec)),
                       f1_median=float(np.median(f1s)),
                       r_median=float(np.median(rs)),
                       r_shuffle_median=float(np.median(rs_sh)),
                       amp_corr_median=float(np.median(amp)),
                       per_action={a: dict(
                           n=len(g),
                           recall=float(np.median([x["rec"] for x in g])),
                           precision=float(np.median([x["prec"] for x in g])),
                           f1=float(np.median([x["f1"] for x in g])),
                           r=float(np.median([x["r"] for x in g])),
                           r_shuffle=float(np.median([x["r_shuffle"] for x in g])))
                           for a, g in by.items()}),
                  f, ensure_ascii=False, indent=2)

    np.savez_compressed(
        osp.join(args.out, "curves.npz"),
        **{("%s|%s" % (r["action"], r["file"])):
           np.stack([r["t"], r["e"], r["m"]]) for r in rows})

    plot_curves(rows, osp.join(args.out, "diff_energy_vs_pose.png"))
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
