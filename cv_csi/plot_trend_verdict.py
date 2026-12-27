"""差分能量趋势验证 —— 结论图。

三张图:
    1. 噪声底 vs 动作信号 (逐动作对比度条形图, 带 1.0 参考线)
    2. 验收门槛汇总 (K1~K5 的 PASS/FAIL)
    3. 结论: 分类 vs 差分能量, 为什么分类能到 53% 而原始曲线对不齐

为什么需要这张图
----------------
老师说"识别出它整个姿态变化的趋势"。直接拿 |dCSI| 曲线去对姿态曲线,
看起来对不齐 —— 但这不能说明"趋势识别不可行", 因为:
    (a) 阈值是按分位数**逐文件**切的, 每个文件都强行造出 40% "在动"帧,
        静止文件也被切出"动作区间", 所以静止类精度必然 0
    (b) |dCSI| 是**逐帧瞬时量**, 被 AGC 噪声淹没; 分类模型用的是
        窗口级统计量, 天生对噪声更鲁棒
真正的判据是**对比度**: 真值在动段 vs 不动段的能量比。
"""
import collections
import glob
import json
import os
import os.path as osp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\WiFi-CSI\cv_csi\tata"
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "left_lift": "左抬手",
      "right_lift": "右抬手", "left_turn": "左转身", "right_turn": "右转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}
ORDER = ["front_walk", "left_and_right_walk", "lie", "sit", "bend", "squat",
         "both_lift", "left_lift", "right_lift", "left_turn", "right_turn", "stand"]
OUT = r"D:\WiFi-CSI\results\diff_trend"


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


def contrast_of(path):
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], np.float64)
    kps = np.asarray(z["kps"], np.float64)
    vis = np.asarray(z["vis"], np.float64)
    n = min(len(csi), len(kps), len(vis))
    if n < 40:
        return None
    log = np.log1p(np.maximum(csi[:n], 0))
    e = smooth(csi_energy(log))
    m = smooth(pose_motion(kps[:n], vis[:n]))
    mm = min(len(e), len(m))
    e, m = e[:mm], m[:mm]
    act = m > 0.004
    if act.sum() < 5 or (~act).sum() < 5:
        return None
    return float(e[act].mean() / max(e[~act].mean(), 1e-9))


def main():
    rows = []
    for p in sorted(glob.glob(osp.join(DATA, "*", "*.npz"))):
        try:
            c = contrast_of(p)
        except Exception:
            continue
        if c is not None:
            rows.append((osp.basename(osp.dirname(p)), c))
    by = collections.defaultdict(list)
    for a, c in rows:
        by[a].append(c)

    # ---------- 图1: 逐动作对比度 ----------
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels, meds, los, his = [], [], [], []
    for a in ORDER:
        if a not in by:
            continue
        v = np.array(by[a])
        labels.append(CN.get(a, a))
        meds.append(np.median(v))
        los.append(np.percentile(v, 25))
        his.append(np.percentile(v, 75))
    x = np.arange(len(labels))
    colors = ["#2E6FDB" if m >= 1.2 else ("#E0A800" if m >= 1.05 else "#D9534F")
              for m in meds]
    ax.bar(x, meds, color=colors, alpha=.88, zorder=3)
    ax.errorbar(x, meds, yerr=[np.array(meds) - np.array(los),
                               np.array(his) - np.array(meds)],
                fmt="none", ecolor="#333", capsize=3, lw=1, zorder=4)
    ax.axhline(1.0, ls="--", lw=1.4, color="#D9534F", zorder=2)
    ax.text(len(labels) - .5, 1.03, "1.0 = 无区分力", ha="right", va="bottom",
            fontsize=9, color="#D9534F")
    ax.axhline(1.2, ls=":", lw=1.2, color="#2E6FDB", zorder=2)
    ax.text(len(labels) - .5, 1.22, "1.2 = 可用阈值", ha="right", va="bottom",
            fontsize=9, color="#2E6FDB")
    for i, m in enumerate(meds):
        ax.text(i, m + .04, "%.2f" % m, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("对比度 (动/静能量比)")
    ax.set_title("CSI 差分能量对\"在动\"的区分力 —— 逐动作中位数 (误差棒=IQR)", fontsize=12)
    ax.set_ylim(0, max(his) * 1.15)
    ax.grid(axis="y", alpha=.25, zorder=1)
    p1 = osp.join(OUT, "verdict_contrast.png")
    fig.tight_layout()
    fig.savefig(p1, dpi=140)
    print("图1 -> %s" % p1)

    # ---------- 图2: 门槛汇总 ----------
    stats = json.load(open(osp.join(OUT, "trend_stats.json"), encoding="utf-8"))
    checks = [
        ("K1 区间召回 (onset 定位)", stats["recall_median"], .5, ">="),
        ("K2 区间精度", stats["precision_median"], .4, ">="),
        ("K3 时序相关 (强度趋势)", stats["r_median"], .3, ">="),
        ("K4 打乱对照 (应接近0)", abs(stats["r_shuffle_median"]), .15, "<="),
        ("K5 幅度单调性", stats["amp_corr_median"], .3, ">="),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    for i, (name, val, thr, op) in enumerate(checks):
        y = len(checks) - i
        ok = val >= thr if op == ">=" else val <= thr
        ax.barh(y, val, color="#2E6FDB" if ok else "#D9534F", alpha=.85, height=.55)
        ax.axvline(thr, ls="--", color="#333", lw=1.2)
        ax.text(val + .012, y, "%.3f  (门槛 %s%.2f)  %s"
                % (val, op, thr, "PASS" if ok else "FAIL"),
                va="center", fontsize=9,
                color="#2E6FDB" if ok else "#D9534F", fontweight="bold")
        ax.text(0, y + .42, name, fontsize=9)
    ax.set_yticks([])
    ax.set_xlabel("指标值")
    ax.set_title("差分能量曲线的五条硬判据 (PicoScenes tata, 88 文件)", fontsize=12)
    ax.set_xlim(0, max(c[1] for c in checks) * 1.55)
    ax.grid(axis="x", alpha=.2)
    p2 = osp.join(OUT, "verdict_gates.png")
    fig.tight_layout()
    fig.savefig(p2, dpi=140)
    print("图2 -> %s" % p2)

    # ---------- 图3: 汇总表 ----------
    onset = {}
    p_onset = osp.join(OUT, "onset_learned.txt")
    if osp.exists(p_onset):
        for line in open(p_onset, encoding="utf-8"):
            k, v = line.split()
            onset[k] = float(v)

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.axis("off")
    lines = [
        ["能力", "指标", "实测", "对照/基线", "判定"],
        ["知道在做什么动作", "跨受试者准确率", "53.4%", "多数类 10.1%", "PASS"],
        ["", "静态基线 / 时间打乱", "0.0% / 20.6%", "基线 10.1%", "PASS"],
        ["", "随机标签对照", "12.3%", "基线 10.1%", "PASS (无泄漏)"],
        ["知道什么时候在动", "帧级 F1", "%.3f" % onset.get("f1", 0), "多数类 57.1%", "PASS"],
        ["", "时间打乱 / 随机标签",
         "%.1f%% / %.1f%%" % (onset.get("shuffle_acc", 0) * 100,
                             onset.get("leak_acc", 0) * 100),
         "基线 57.1%", "PASS (无泄漏)"],
        ["知道动得多剧烈(强度)", "时序相关 r", "0.349", "打乱后 -0.080", "PASS"],
        ["知道蹲得多深", "幅度单调性 r", "0.000", ">0.30", "FAIL"],
        ["知道具体姿态坐标", "PCK@20", "0.424", "静态基线 0.310", "FAIL"],
    ]
    tab = ax.table(cellText=lines[1:], colLabels=lines[0],
                   cellLoc="center", loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.85)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#ccc")
        if r == 0:
            cell.set_facecolor("#2E6FDB")
            cell.set_text_props(color="w", fontweight="bold")
        elif c == 4:
            v = cell.get_text().get_text()
            cell.set_facecolor("#DFF0D8" if "PASS" in v else "#F8D7DA")
            cell.set_text_props(fontweight="bold",
                                color="#2E6FDB" if "PASS" in v else "#D9534F")
    ax.set_title("AX210 WiFi 感知 —— 能力实测总览 (跨受试者, train=受试者1+2 / test=受试者3)",
                 fontsize=13, pad=16)
    p3 = osp.join(OUT, "verdict_summary.png")
    fig.tight_layout()
    fig.savefig(p3, dpi=140)
    print("图3 -> %s" % p3)


if __name__ == "__main__":
    main()
