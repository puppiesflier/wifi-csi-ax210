"""生成动作分类结果的可视化: 验收对照图 + 混淆矩阵 + 逐类 P/R/F1。"""
import argparse
import csv
import json
import os
import os.path as osp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    args = ap.parse_args()

    summaries = []
    for root in args.roots:
        p = osp.join(root, "summary.json")
        if osp.exists(p):
            summaries.append((root, json.load(open(p, encoding="utf-8"))))
    if not summaries:
        raise SystemExit("找不到 summary.json")

    n = len(summaries)
    fig, axes = plt.subplots(2, n, figsize=(7.5 * n, 10.5), layout="constrained",
                             squeeze=False)

    for col, (root, s) in enumerate(summaries):
        name = osp.basename(root)
        cn = s.get("classes_cn", {})
        per = s["per_class"]
        classes = [r["action"] for r in per]
        labels = [r["action_cn"] for r in per]

        # (1) 验收对照: 真实 vs 三条反事实基线
        ax = axes[0][col]
        labs = ["真实 CSI\n(模型)", "多数类\n基线", "静态基线\n(零动作动态)", "时间打乱\n(保留边际)"]
        vals = [s["test_accuracy"] * 100, s["majority_baseline"] * 100,
                s["static_baseline_accuracy"] * 100, s["shuffle_baseline_accuracy"] * 100]
        bars = ax.bar(labs, vals, color=["#326caa", "#c9d6e2", "#9a9a9a", "#b8b8b8"], width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, "%.1f%%" % v,
                    ha="center", fontsize=10)
        ax.set_ylabel("准确率")
        ax.set_ylim(0, max(vals) * 1.28)
        ax.set_title("%s | 验收门槛\nΔ基线%+.1f Δ静态%+.1f Δ打乱%+.1f"
                     % (name, s["gain_vs_majority"] * 100, s["gain_vs_static"] * 100,
                        s["gain_vs_shuffle"] * 100), fontsize=11)
        ax.grid(axis="y", alpha=0.2)

        # (2) 混淆矩阵
        ax = axes[1][col]
        M = np.load(osp.join(root, "predictions.npz"), allow_pickle=True)
        true, pred = M["true"], M["pred"]
        present = [r["action"] for r in per if r["present_in_test"]]
        if present:
            idx = {c: i for i, c in enumerate(classes)}
            cm = np.zeros((len(classes), len(classes)), int)
            for t, p in zip(true, pred):
                cm[idx[t], idx[p]] += 1
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("预测")
            ax.set_ylabel("真实")
            for i in range(len(classes)):
                for j in range(len(classes)):
                    if cm[i, j]:
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                                color="white" if cm[i, j] > cm.max() * 0.5 else "#222")
            for i, c in enumerate(classes):
                if c not in present:
                    ax.get_xticklabels()[i].set_color('#c00000')
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title("混淆矩阵 (行=真实, 列=预测; 红色=测试集无此类)", fontsize=11)

    fig.suptitle("AX210 192维 CSI 动作分类 —— 跨受试者 (test=受试者3) 与反事实基线对照",
                 fontsize=14)
    out = osp.join(args.roots[0], "action_cls_summary.png")
    fig.savefig(out, dpi=130)
    print("saved", out)

    # ---- 逐类条形图 (两个方案并排, 按类别名对齐) ----
    if n >= 2:
        all_actions = []
        for _, s in summaries:
            for r in s["per_class"]:
                if r["action"] not in all_actions:
                    all_actions.append(r["action"])
        cn_map = {r["action"]: r["action_cn"] for _, s in summaries for r in s["per_class"]}
        fig2, ax2 = plt.subplots(figsize=(13, 5.5), layout="constrained")
        x = np.arange(len(all_actions))
        w = 0.38
        for k, (root, s) in enumerate(summaries):
            lookup = {r["action"]: r for r in s["per_class"]}
            f1, rec = [], []
            for a in all_actions:
                r = lookup.get(a)
                if r is None:
                    f1.append(0.0); rec.append(0.0)
                else:
                    f1.append(r["f1"]); rec.append(r["recall"])
            xs = x + (k - 0.5) * w
            ax2.bar(xs - w / 4, f1, w / 2, label="%s F1" % osp.basename(root),
                    color=["#326caa", "#7aa6c9"][k])
            ax2.bar(xs + w / 4, rec, w / 2, label="%s 召回" % osp.basename(root),
                    color=["#a8c4dd", "#c9d6e2"][k], alpha=.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels([cn_map[a] for a in all_actions],
                            rotation=30, ha="right", fontsize=9)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("F1 / 召回")
        ax2.set_title("逐类表现对比 (类别名按语义对齐; 测试集无该类时为 0)", fontsize=12)
        ax2.legend(fontsize=8, ncol=2)
        ax2.grid(axis="y", alpha=0.2)
        out2 = osp.join(args.roots[0], "per_class_compare.png")
        fig2.savefig(out2, dpi=130)
        print("saved", out2)


if __name__ == "__main__":
    main()
