"""生成 真值 vs WiFlow预测 的骨架对比图 (复刻 pose_recon_plot.py 样式)。

用法:
    python plot_wiflow_ax210.py [--out-dir D:\\WiFi-CSI\\results\\wiflow_ax210]

每个 (源文件, 动作) 组输出一张 3x2 图:
    左列 = 摄像头真值骨架 (绿)
    右列 = WiFlow 预测骨架 (蓝)
    3 行取该片段窗口的 20% / 50% / 80% 位置
"""
import argparse
import collections
import json
import os
import os.path as osp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

LINKS = [(0, 1), (1, 8),
         (1, 2), (2, 3), (3, 4),
         (1, 5), (5, 6), (6, 7),
         (8, 9), (8, 12),
         (9, 10), (10, 11),
         (12, 13), (13, 14)]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw_skel(ax, kp, color, bounds=None):
    kp = np.asarray(kp, dtype=np.float64).reshape(15, 2)
    for a, b in LINKS:
        ax.plot([kp[a, 0], kp[b, 0]], [kp[a, 1], kp[b, 1]],
                "-o", color=color, ms=4, lw=1.6, alpha=0.9)
    for i in range(15):
        ax.plot(kp[i, 0], kp[i, 1], "o", color=color, ms=2.5, alpha=0.75)
    if bounds is None:
        lo = np.minimum(kp.min(axis=0), 0.0)
        hi = np.maximum(kp.max(axis=0), 1.0)
        pad = 0.08 * (hi - lo)
        bounds = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    x0, x1, y0, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)          # 图像坐标: y 向下
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(np.linspace(x0, x1, 5))
    ax.set_yticks(np.linspace(y0, y1, 5))
    ax.tick_params(labelsize=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\WiFi-CSI\results\wiflow_ax210")
    args = ap.parse_args()
    root = args.root

    npz = osp.join(root, "preds_test.npz")
    if not osp.exists(npz):
        raise SystemExit("找不到 %s, 请先训练" % npz)
    d = np.load(npz, allow_pickle=True)
    pred, Y = d["pred"], d["Y"]
    src, frame, t, action = d["src"], d["frame"], d["t"], d["action"]
    mask = d["mask"]
    # 画图用绝对坐标真值; 预测是 body_canonical 空间的, 需按真值反变换回绝对坐标
    Y_abs = d["Y_abs"] if "Y_abs" in d.files else Y

    def to_absolute(pred_c, y_abs):
        """canonical -> absolute: 用真值的 MidHip 位置和躯干尺度做逆变换。"""
        torso = np.linalg.norm(y_abs[:, 2] - y_abs[:, 12], axis=-1)
        scale = torso / 0.218
        out = pred_c.copy()
        out = out / scale[:, None, None] + (y_abs[:, 8:9] - 0.3) / scale[:, None, None]
        return out

    cn = {}
    mp = osp.join(root, "metrics.json")
    if osp.exists(mp):
        cn = json.load(open(mp, encoding="utf-8")).get("action_cn", {})

    groups = collections.OrderedDict()
    for i in range(len(src)):
        groups.setdefault((str(src[i]), str(action[i])), []).append(i)

    made = 0
    for (srcf, act), idxs in groups.items():
        idxs = np.array(idxs)
        if len(idxs) < 3:
            continue
        idxs = idxs[np.argsort(t[idxs])]
        picks = [idxs[int(len(idxs) * f)] for f in (0.2, 0.5, 0.8)]
        stem = osp.splitext(osp.basename(srcf))[0]
        act_cn = cn.get(act, act)
        dst = osp.join(root, "heldout_group3__%s__%s.npz.png" % (act_cn, stem))

        fig, axes = plt.subplots(3, 2, figsize=(10, 13))
        pred_abs = to_absolute(pred[idxs], Y_abs[idxs])
        for r, i in enumerate(picks):
            local = list(idxs).index(i)
            ax = axes[r, 0]
            draw_skel(ax, Y_abs[i], "tab:green")
            ax.set_title("相机真值 | 帧 %d / %.2fs" % (frame[i], t[i]), fontsize=10)
            ax = axes[r, 1]
            draw_skel(ax, pred_abs[local], "tab:blue")
            ax.set_title("WiFlow预测 | 帧 %d / %.2fs" % (frame[i], t[i]), fontsize=10)
        fig.suptitle("%s | 第3组测试片段 | 固定取有效窗口20%% / 50%% / 80%%位置" % act_cn,
                     fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(dst, dpi=100)
        plt.close(fig)
        made += 1

    # ---- 指标汇总图 ----
    mp = osp.join(root, "metrics.json")
    if osp.exists(mp):
        m = json.load(open(mp, encoding="utf-8"))
        by_act = m["test_by_action"]
        acts = [a for a in sorted(by_act) if by_act[a]["pck20"] is not None]
        pck = [by_act[a]["pck20"] for a in acts]
        mpjpe = [by_act[a]["mpjpe"] for a in acts]
        labels = [cn.get(a, a) for a in acts]

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
        ax = axes[0]
        x = np.arange(len(acts))
        ax.bar(x, pck, color="#326caa", width=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.0); ax.set_ylabel("PCK@20"); ax.set_title("测试集逐动作 PCK@20 (受试者3)", fontsize=11)
        for i, v in enumerate(pck):
            ax.text(i, v + 0.02, "%.3f" % v, ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.2)

        ax = axes[1]
        ax.bar(x, mpjpe, color="#7aa6c9", width=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("MPJPE (归一化坐标)"); ax.set_title("测试集逐动作 MPJPE (越低越好)", fontsize=11)
        for i, v in enumerate(mpjpe):
            ax.text(i, v + 0.005, "%.4f" % v, ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.2)

        ov = m["test_overall"]
        fig.suptitle("AX210 192维 CSI -> WiFlow 姿态回归 | 方案B | 整体 PCK@20 %.3f, MPJPE %.4f"
                     % (ov["pck20"] or 0, ov["mpjpe"] or 0), fontsize=13)
        fig.savefig(osp.join(root, "comparison_summary.png"), dpi=130)
        plt.close(fig)

    print("生成 %d 张骨架对比图 + 指标汇总图 -> %s" % (made, root))


if __name__ == "__main__":
    main()
