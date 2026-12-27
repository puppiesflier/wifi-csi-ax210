"""差分能量曲线的两个关键诊断。

诊断 A: "静止" 类的 0.000 是**指标退化**还是**真误报**?
    静止文件里真值动作区间本来就是空的, 所以区间精度必然是 0
    (公式无真值区间可落). 真正该看的是**误报率**:
    静止文件里有多少比例的帧被 CSI 判为"在动"。
    这个数决定部署时"没人动的时候会不会一直报警"。

诊断 B: "抬手" 类 (抬双手/左抬手) 区间召回 0.000 是**阈值问题**还是**真的没信号**?
    区分办法: 固定用**真值动作区间**做 mask, 看 CSI 能量在
    "真值在动" vs "真值不动" 两段的均值比 (对比度)。
    如果比值 ≈ 1 -> 手臂动作对 192 维 CSI 幅值的影响低于噪声底, 物理上确实难测。
    如果比值 > 1.2 但区间召回仍是 0 -> 是阈值/区间切分的问题, 可以修。

输出
----
    每个文件: 动作类别 / 对比度 / 静止误报率 / 区间召回
"""
import collections
import glob
import os.path as osp

import numpy as np

DATA = r"D:\WiFi-CSI\cv_csi\tata"
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "left_lift": "左抬手",
      "right_lift": "右抬手", "left_turn": "左转身", "right_turn": "右转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def csi_energy(log):
    return np.abs(np.diff(log, axis=0)).mean(axis=1)


def pose_motion(kps, vis):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.maximum(np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1), 1e-6)
    return (np.sum(np.where(adj, step, 0.0), axis=1)
            / np.maximum(adj.sum(axis=1), 1)) / torso[1:]


def analyse(path):
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], np.float64)
    ts = np.asarray(z["ts"], np.float64)
    kps = np.asarray(z["kps"], np.float64)
    vis = np.asarray(z["vis"], np.float64)
    n = min(len(csi), len(ts), len(kps), len(vis))
    if n < 40 or csi.shape[1] != 192:
        return None
    csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
    log = np.log1p(np.maximum(csi, 0))
    e = smooth(csi_energy(log))
    m = smooth(pose_motion(kps, vis))
    mm = min(len(e), len(m))
    e, m = e[:mm], m[:mm]

    # 真值"在动" mask: 用**绝对**阈值 (运动量 / 躯干长 > 0.004)
    # 不用分位数, 因为分位数会让每个文件都强行产生 40% 的"在动"帧
    thr_abs = 0.004
    act = m > thr_abs
    if act.sum() < 5:
        return None

    # 对比度: 真值在动段的能量 / 不动段的能量
    contrast = float(e[act].mean() / max(e[~act].mean(), 1e-9)) if (~act).sum() > 5 else 0.0

    # 真值"基本静止"帧 (运动量 < 分位20) 上, CSI 能量相对全段均值的抬高
    quiet = m < np.percentile(m, 20)
    fa = float((e[quiet] > e.mean()).mean()) if quiet.sum() > 5 else 0.0

    # 噪声底: 全文件能量的变异系数 (越小说明信道越平稳)
    cv = float(e.std() / max(e.mean(), 1e-9))

    return dict(action=osp.basename(osp.dirname(path)),
                file=osp.basename(path),
                contrast=contrast, quiet_fa=fa, cv=cv,
                act_frac=float(act.mean()),
                e_act=float(e[act].mean()), e_quiet=float(e[~act].mean()))


def main():
    files = sorted(glob.glob(osp.join(DATA, "*", "*.npz")))
    rows = []
    for p in files:
        try:
            r = analyse(p)
        except Exception as ex:
            print("!! %s: %s" % (osp.basename(p), ex))
            continue
        if r:
            rows.append(r)

    print("=" * 84)
    print("诊断: CSI 差分能量的对比度 / 静止误报")
    print("=" * 84)
    print("对比度 = 真值在动段能量 / 不动段能量  (>1.2 说明动作在 CSI 里有痕迹)")
    print("静止误报 = 真值最安静的 20% 帧里, CSI 能量高于全段均值的比例")
    print()

    by = collections.defaultdict(list)
    for r in rows:
        by[r["action"]].append(r)

    print("  %-10s %5s %10s %10s %10s %10s" %
          ("动作", "文件数", "对比度中位", "最小", "静止误报", "变异系数"))
    for a in sorted(by):
        g = by[a]
        cs = [x["contrast"] for x in g]
        print("  %-10s %5d %10.3f %10.3f %10.3f %10.3f"
              % (CN.get(a, a), len(g), np.median(cs), min(cs),
                 np.median([x["quiet_fa"] for x in g]),
                 np.median([x["cv"] for x in g])))

    allc = np.array([r["contrast"] for r in rows])
    print("\n全局: 对比度中位 %.3f  (>1.2 占比 %.0f%%, >1.05 占比 %.0f%%)"
          % (np.median(allc), 100 * (allc > 1.2).mean(), 100 * (allc > 1.05).mean()))

    print("\n抬手类逐文件 (对比度):")
    for a in ("both_lift", "left_lift", "right_lift"):
        g = sorted(by.get(a, []), key=lambda x: -x["contrast"])
        for x in g[:5]:
            print("    %-18s 对比度 %.3f  静止误报 %.3f  在动帧占比 %.2f"
                  % (x["file"], x["contrast"], x["quiet_fa"], x["act_frac"]))

    print("\n静止类逐文件 (静止误报):")
    for x in sorted(by.get("stand", []), key=lambda y: -y["quiet_fa"])[:5]:
        print("    %-18s 静止误报 %.3f  对比度 %.3f"
              % (x["file"], x["quiet_fa"], x["contrast"]))


if __name__ == "__main__":
    main()
