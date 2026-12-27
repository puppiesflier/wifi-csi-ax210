"""生成 v2 结果的骨架对比图 + 验收汇总图。

对比图格式与官方 results/group4_comparisons 一致:
  左列 = 摄像头真值骨架 (绿), 右列 = WiFlow 预测骨架 (蓝)
  3 行取该片段有效窗口的 20% / 50% / 80% 位置

新增: 第三列 = 静态基线预测 (灰), 直观显示"模型比静态基线好在哪"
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
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(np.linspace(x0, x1, 5))
    ax.set_yticks(np.linspace(y0, y1, 5))
    ax.tick_params(labelsize=6)


def to_absolute(pred_c, y_abs):
    """canonical -> absolute: 用真值的 MidHip 位置和 |kps[2]-kps[12]| 尺度做逆变换。"""
    scale = np.linalg.norm(y_abs[:, 2] - y_abs[:, 12], axis=-1) / 0.218
    return pred_c / scale[:, None, None] + (y_abs[:, 8:9] - 0.3) / scale[:, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\WiFi-CSI\results\wiflow_ax210_v2")
    args = ap.parse_args()
    root = args.root

    npz = osp.join(root, "preds_test.npz")
    if not osp.exists(npz):
        raise SystemExit("找不到 %s" % npz)
    d = np.load(npz, allow_pickle=True)
    pred, Y = d["pred"], d["Y"]
    src, frame, t, action = d["src"], d["frame"], d["t"], d["action"]
    Y_abs = d["Y_abs"] if "Y_abs" in d.files else Y
    pred_static = d["pred_static"] if "pred_static" in d.files else None
    pred_mean = d["pred_mean_pose"] if "pred_mean_pose" in d.files else None

    cn = {}
    mp = osp.join(root, "metrics.json")
    metrics = json.load(open(mp, encoding="utf-8")) if osp.exists(mp) else {}
    cn = metrics.get("action_cn", {})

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

        ncol = 3 if pred_static is not None else 2
        fig, axes = plt.subplots(3, ncol, figsize=(5 * ncol, 13))
        pred_abs = to_absolute(pred[idxs], Y_abs[idxs])
        stat_abs = to_absolute(pred_static[idxs], Y_abs[idxs]) if pred_static is not None else None
        for r, i in enumerate(picks):
            local = list(idxs).index(i)
            ax = axes[r, 0]
            draw_skel(ax, Y_abs[i], "tab:green")
            ax.set_title("相机真值 | 帧 %d / %.2fs" % (frame[i], t[i]), fontsize=10)
            ax = axes[r, 1]
            draw_skel(ax, pred_abs[local], "tab:blue")
            ax.set_title("WiFlow预测 | 帧 %d / %.2fs" % (frame[i], t[i]), fontsize=10)
            if stat_abs is not None:
                ax = axes[r, 2]
                draw_skel(ax, stat_abs[local], "tab:gray")
                ax.set_title("静态基线预测(对照) | 帧 %d" % frame[i], fontsize=10)
        fig.suptitle("%s | 第3组测试片段 | 固定取有效窗口20%% / 50%% / 80%%位置" % act_cn,
                     fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(dst, dpi=100)
        plt.close(fig)
        made += 1

    # ---- 验收汇总图 ----
    if metrics:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
        ax = axes[0]
        tm = metrics["test_real_csi"]; tmean = metrics["test_mean_pose"]
        tst = metrics["test_static_baseline"]
        labels = ["真实CSI\n(模型)", "mean_pose\n基线", "静态基线CSI\n(零动作信息)"]
        vals = [tm["pck20"] * 100, tmean["pck20"] * 100, tst["pck20"] * 100]
        bars = ax.bar(labels, vals, color=["#326caa", "#c9d6e2", "#9a9a9a"], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, "%.1f%%" % v,
                    ha="center", fontsize=10)
        ax.set_ylabel("PCK@20")
        ax.set_ylim(0, max(vals) * 1.25)
        g_st = metrics["gain_vs_static"]; g_mn = metrics["gain_vs_mean_pose"]
        ax.set_title("验收门槛: 真实CSI 必须同时超过两条基线\n"
                     "Δ静态=%+.4f %s | Δmean=%+.4f %s"
                     % (g_st, "PASS" if metrics["gate_B_beat_static"] else "FAIL",
                        g_mn, "PASS" if metrics["gate_A_beat_mean_pose"] else "FAIL"),
                     fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        if "group_sensitivity" in metrics:
            ax2 = ax.inset_axes([0.62, 0.62, 0.35, 0.32])
            gs_ = metrics["group_sensitivity"]
            ax2.bar(range(len(gs_)), gs_, color="#326caa", width=0.7)
            ax2.set_title("分组敏感度", fontsize=8)
            ax2.tick_params(labelsize=6)
            ax2.set_xticks(range(len(gs_)))

        ax = axes[1]
        by_act = metrics["test_by_action"]
        acts = [a for a in sorted(by_act) if by_act[a]["pck20"] is not None]
        pck = [by_act[a]["pck20"] * 100 for a in acts]
        mpj = [by_act[a]["mpjpe"] for a in acts]
        x = np.arange(len(acts))
        ax.bar(x, pck, color="#326caa", width=0.6)
        ax.set_xticks(x); ax.set_xticklabels([cn.get(a, a) for a in acts],
                                            rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 105); ax.set_ylabel("PCK@20")
        ax.set_title("逐动作 PCK@20 (受试者3)", fontsize=11)
        for i, v in enumerate(pck):
            ax.text(i, v + 1.5, "%.1f" % v, ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.2)

        ov = metrics["test_real_csi"]
        fig.suptitle("AX210 192维 CSI -> %s | 方案B | "
                     "PCK@20 %.3f  MPJPE %.4f | 塌缩比 %.2f"
                     % (metrics.get("arch", "WiFlow"),
                        ov["pck20"] or 0, ov["mpjpe"] or 0,
                        metrics.get("dispersion_ratio", 0)),
                     fontsize=12)
        fig.savefig(osp.join(root, "acceptance_summary.png"), dpi=130)
        plt.close(fig)

    print("生成 %d 张骨架对比图 + 验收汇总图 -> %s" % (made, root))


if __name__ == "__main__":
    main()
