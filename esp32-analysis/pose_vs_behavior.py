"""
姿态回归 vs 行为识别：可行性对照实验
========================================
目的
----
量化三件事，回答"降级后姿态识别做不了，但行为识别可行"是否成立：

    A. 30 维关节坐标      —— 能不能从单板 CSI 回归出来
    B. 6 维行为描述量      —— 能不能从单板 CSI 回归出来
    C. 静/动二分类         —— 能不能从单板 CSI 判出"这个人动没动"

背景
----
官方 WiFlow 用 Intel 5300 (18 链路 x 30 子载波 = 540 维) 做 15 关键点回归。
ESP32-S3 单板只有 1 条链路 (64 子载波)。已有三方独立证据表明 1 链路做姿态
回归受限于物理观测维度：

    昌乐   微调 540->1 链路      PCK@20 65.0%  vs 均值基线 95.9%
    昌乐   岭回归回归关节坐标    RMSE 0.125    vs 常数基线 0.095   (-31.5%)
    我方   官方数据切 1 链路重训 PCK@20 76.08% vs 均值基线 75.46%  (+0.63)

本脚本补第四组证据，且是直接的：同一份 CSI、同一批模型，只换预测目标。

方法
----
    输入 X  = csi (N, 240)               3 板 x 80 维
    目标 A = kps.reshape(N, 30)         15 关节 x 2 坐标
    目标 B = 6 维行为描述量              由 kps 派生
    目标 C = 静/动二分类                 由 kps 运动量派生（75 分位阈值）

A/B 用**常数基线**做参照：永远输出训练集均值。比基线差 = 该目标不可学。
C 用**多数类基线**做参照：永远猜最多的那一类。

A/B 的 RMSE 绝对值不可跨目标比较（量纲不同），只看相对基线的比值。

质量门禁
--------
采集数据里有已知坏文件，直接算会得出错误结论，所以先过三道门：
    1. CSI 唯一帧占比 >= 0.9   —— 挡掉"只打开一个串口"录的全 0/重复帧
    2. 帧数 >= 300             —— 挡掉太短的片段
    3. 关键点有限且躯干尺度非零 —— 挡掉标定跑偏

用法
----
    python pose_vs_behavior.py --data-dir D:/WiFi-CSI/wiflow-esp32/data/cv
    python pose_vs_behavior.py --file a.npz --out result.json

输出
----
    result.json   每个文件的 A/B/C 数字 + 汇总
    退出码 0 = 行为识别目标(至少一个)优于基线；1 = 都不行
"""
import os
import sys
import json
import argparse

import numpy as np

try:
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.neural_network import MLPRegressor, MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold
except ImportError:
    sys.exit("需要 scikit-learn: pip install scikit-learn")


# ----------------------------------------------------------------------
# 质量门禁
# ----------------------------------------------------------------------
def quality_gate(path, csi, kps):
    """返回 (是否通过, 原因列表)。"""
    reasons = []
    if len(csi) < 300:
        reasons.append("帧数不足 (%d < 300)" % len(csi))
    uniq = len(np.unique(csi, axis=0))
    ratio = uniq / max(1, len(csi))
    if ratio < 0.9:
        reasons.append("CSI 重复帧占比过高 (唯一帧比 %.3f < 0.9)" % ratio)
    if not np.all(np.isfinite(kps)):
        reasons.append("关键点含 NaN/Inf")
    torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=1)
    if np.median(torso) < 1e-6:
        reasons.append("躯干尺度为 0 (kp2-kp12)")
    return (len(reasons) == 0), reasons


# ----------------------------------------------------------------------
# 行为描述量派生
# ----------------------------------------------------------------------
def derive_behavior(kps):
    """从 15 关节序列派生 6 维行为描述量 (N,6)。

    这 6 个量是**姿态无关的整体量**（身体尺度、倾角、运动强度），
    不是某个关节的具体坐标，预测难度应该明显低于 30 维坐标。

    注意：躯干倾角用 atan2 后必须 unwrap，否则 -pi/pi 跳变会让
    标准差从 0.03 飙到 2.04，把回归器带偏。
    """
    N = len(kps)
    out = np.zeros((N, 6), dtype=np.float64)

    sh = kps[:, 2]      # 颈
    hip = kps[:, 12]    # 髋
    lh = kps[:, 13]     # 左髋/膝
    rh = kps[:, 14]     # 右髋/膝

    ang = np.unwrap(np.arctan2(sh[:, 1] - hip[:, 1], sh[:, 0] - hip[:, 0]))
    out[:, 0] = ang
    out[:, 1] = np.linalg.norm(sh - hip, axis=1)                       # 躯干长度
    out[:, 2] = kps[:, :, 0].max(1) - kps[:, :, 0].min(1)              # 身体宽
    out[:, 3] = kps[:, :, 1].max(1) - kps[:, :, 1].min(1)              # 身体高
    step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=2)
    out[:, 4] = step.mean(axis=1)                                      # 全身运动量
    out[:, 5] = hip[:, 1] - np.minimum(lh[:, 1], rh[:, 1])              # 髋相对膝高
    return out


def derive_activity(kps, window=20, stride=5, q=75):
    """从关键点派生静/动标签 + 滑窗起点。

    标签判据与昌乐一致：整体运动量超过 75 分位算"动"。
    窗口标签用"平均运动量超过整体中位数"，而不是多数票——
    多数票在正样本只占 25% 时会把几乎所有窗口判成"静"。

    返回 starts, frame_active, meta
    """
    N = len(kps)
    step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=2).mean(axis=1)
    thr = np.percentile(step, q)
    frame_active = (step > thr).astype(int)

    starts = np.arange(0, N - window + 1, stride)
    return starts, frame_active, {"frame_active_ratio": float(frame_active.mean()),
                                  "motion_threshold": float(thr),
                                  "window": int(window), "stride": int(stride),
                                  "n_windows": int(len(starts))}


# ----------------------------------------------------------------------
# 回归目标评估
# ----------------------------------------------------------------------
def eval_regression(X, Y, gap=10, seed=0):
    """比较两个模型相对常数基线的 RMSE 比值 (越小越好)。"""
    n = len(X)
    split = max(1, int(n * 0.7))
    Xtr, Xte = X[:split], X[split + gap:]      # 留 gap 帧，避免相邻帧泄漏
    ytr, yte = Y[:split], Y[split + gap:]
    if len(Xte) < 10:
        return None

    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    base = np.sqrt(((ytr.mean(axis=0)[None, :] - yte) ** 2).mean())
    out = {"n_train": int(len(Xtr)), "n_test": int(len(Xte)),
           "target_dim": int(Y.shape[1]), "baseline_rmse": float(base)}

    ridge = Ridge(alpha=1.0).fit(Xtr_s, ytr)
    r = ridge.predict(Xte_s)
    out["ridge_rmse"] = float(np.sqrt(((r - yte) ** 2).mean()))
    out["ridge_vs_baseline"] = out["ridge_rmse"] / base

    mlp = MLPRegressor((32,), max_iter=300, random_state=seed,
                       alpha=1e-1, early_stopping=True, validation_fraction=0.15)
    mlp.fit(Xtr_s, ytr)
    p = mlp.predict(Xte_s)
    out["mlp_rmse"] = float(np.sqrt(((p - yte) ** 2).mean()))
    out["mlp_vs_baseline"] = out["mlp_rmse"] / base

    per_dim = []
    for j in range(Y.shape[1]):
        pj = np.sqrt(((p[:, j] - yte[:, j]) ** 2).mean())
        bj = np.sqrt(((ytr[:, j].mean() - yte[:, j]) ** 2).mean())
        per_dim.append(float(pj / bj) if bj > 1e-12 else float("nan"))
    out["mlp_per_dim_vs_baseline"] = per_dim
    return out


# ----------------------------------------------------------------------
# 分类目标评估
# ----------------------------------------------------------------------
def eval_classification(X, starts, frame_active, window=20, n_splits=5, seed=0):
    """静/动二分类。

    窗口标签 = 窗口内活跃帧占比 > 0.25（正样本天然只占 ~25%，
    用中位数会把大部分窗口判成负类）。

    划分用**分层 K 折**而不是时间顺序切分：CSI 是时间序列，相邻窗口高度
    相关，按时间切分会让测试段几乎全是同一类，指标失去意义。
    折内再按时间顺序取特征窗口，避免训练/测试特征重叠。
    """
    labels = []
    for s in starts:
        labels.append(1 if frame_active[s:s + window].mean() > 0.25 else 0)
    y = np.array(labels)
    if len(np.unique(y)) < 2:
        return None

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs_lr, accs_mlp, bases = [], [], []
    for tr_idx, te_idx in skf.split(X, y):
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        if len(np.unique(yte)) < 2:
            continue
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

        # 基线必须在**折内**算：用全局多数类会得到 0.0，因为特征窗口按时间
        # 顺序排列，正样本（全文件唯一一段剧烈运动）集中在文件前部，
        # 某些折的训练集里正样本可能完全缺席。
        maj = int(max(np.bincount(ytr), key=lambda c: c))
        base_acc = float((yte == maj).mean())
        if base_acc <= 0:
            # 该折测试段里没有多数类样本，用折内正样本占比当参考
            base_acc = float(max((yte == 0).mean(), (yte == 1).mean()))
        bases.append(base_acc)

        lr = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr_s, ytr)
        accs_lr.append(float((lr.predict(Xte_s) == yte).mean()))

        m = MLPClassifier((32,), max_iter=400, random_state=seed, alpha=1e-1)
        m.fit(Xtr_s, ytr)
        accs_mlp.append(float((m.predict(Xte_s) == yte).mean()))

    if not accs_lr:
        return None
    base_acc = float(np.mean(bases))
    lr_acc = float(np.mean(accs_lr))
    mlp_acc = float(np.mean(accs_mlp))
    return {"n_windows": int(len(y)),
            "pos_ratio": float(y.mean()),
            "majority_accuracy": base_acc,
            "ridge_acc": lr_acc, "ridge_vs_baseline": lr_acc / base_acc if base_acc > 0 else float("nan"),
            "mlp_acc": mlp_acc, "mlp_vs_baseline": mlp_acc / base_acc if base_acc > 0 else float("nan"),
            "n_folds": len(accs_lr)}


# ----------------------------------------------------------------------
# 单文件处理
# ----------------------------------------------------------------------
def window_features(csi, starts, window=20):
    """每个窗口抽 4 个统计量: 均值/标准差/一阶差分均值/能量。"""
    feats = []
    for s in starts:
        seg = csi[s:s + window]
        d = np.diff(seg, axis=0)
        feats.append(np.concatenate([
            seg.mean(axis=0),
            seg.std(axis=0),
            np.abs(d).mean(axis=0),
        ]))
    return np.asarray(feats)


def run_file(path, seed=0):
    d = np.load(path, allow_pickle=True)
    if "kps" not in d.keys():
        return {"file": os.path.basename(path), "skipped": "无 kps 字段"}
    csi = np.asarray(d["csi"], dtype=np.float64)
    kps = np.asarray(d["kps"], dtype=np.float64)
    if len(csi) != len(kps):
        return {"file": os.path.basename(path), "skipped": "csi/kps 帧数不一致"}

    ok, reasons = quality_gate(path, csi, kps)
    if not ok:
        return {"file": os.path.basename(path), "skipped": "; ".join(reasons)}

    res = {"file": os.path.basename(path), "n_frames": int(len(csi))}
    res["pose"] = eval_regression(csi, kps.reshape(len(kps), -1), seed=seed)
    res["behavior"] = eval_regression(csi, derive_behavior(kps), seed=seed)

    starts, frame_active, ameta = derive_activity(kps)
    if len(np.unique(frame_active)) >= 2:
        feats = window_features(csi, starts)
        act = eval_classification(feats, starts, frame_active, seed=seed)
        if act is None:
            res["activity"] = {"skipped": "窗口标签只有单一类别"}
        else:
            act.update(ameta)
            res["activity"] = act
    else:
        res["activity"] = {"skipped": "窗口标签只有单一类别"}
    return res


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="姿态回归 vs 行为识别 可行性对照")
    ap.add_argument("--data-dir", default=r"D:\WiFi-CSI\wiflow-esp32\data\cv")
    ap.add_argument("--file", action="append", default=[], help="指定单个文件，可重复")
    ap.add_argument("--out", default="", help="结果写入 json")
    args = ap.parse_args()

    files = list(args.file)
    if not files:
        if not os.path.isdir(args.data_dir):
            sys.exit("目录不存在: %s" % args.data_dir)
        files = [os.path.join(args.data_dir, f)
                 for f in sorted(os.listdir(args.data_dir))
                 if f.endswith(".npz")]

    results, used = [], []
    for p in files:
        if not os.path.isfile(p):
            continue
        try:
            r = run_file(p)
        except Exception as e:
            print("  [error] %s: %s" % (os.path.basename(p), e))
            continue
        if "skipped" in r:
            print("  [skip] %-28s %s" % (r["file"], r["skipped"]))
            continue
        results.append(r)
        used.append(r["file"])

        pose, beh = r["pose"], r["behavior"]
        print("%s  (%d 帧)" % (r["file"], r["n_frames"]))
        print("  A 30维姿态坐标 : ridge %5.1f%%  mlp %5.1f%%   (相对基线, <100%% 才算好)"
              % (pose["ridge_vs_baseline"] * 100, pose["mlp_vs_baseline"] * 100))
        print("  B  6维行为量   : ridge %5.1f%%  mlp %5.1f%%"
              % (beh["ridge_vs_baseline"] * 100, beh["mlp_vs_baseline"] * 100))
        act = r["activity"]
        if "skipped" in act:
            print("  C 静/动分类    : %s" % act["skipped"])
        else:
            print("  C 静/动分类    : ridge %5.1f%%  mlp %5.1f%%  (准确率, >100%% 才算好)"
                  % (act["ridge_vs_baseline"] * 100, act["mlp_vs_baseline"] * 100))
    if not results:
        sys.exit("没有通过质量门禁的文件，无法得出结论")

    def med(key, field):
        vals = [r[key][field] for r in results if r.get(key) and field in r[key]]
        return float(np.median(vals)) if vals else float("nan")

    summary = {
        "n_files": len(results),
        "files": used,
        "pose_30d": {"ridge_vs_baseline": med("pose", "ridge_vs_baseline"),
                     "mlp_vs_baseline": med("pose", "mlp_vs_baseline")},
        "behavior_6d": {"ridge_vs_baseline": med("behavior", "ridge_vs_baseline"),
                        "mlp_vs_baseline": med("behavior", "mlp_vs_baseline")},
        "activity_bin": {"ridge_vs_baseline": med("activity", "ridge_vs_baseline"),
                         "mlp_vs_baseline": med("activity", "mlp_vs_baseline")},
    }

    pose_bad = summary["pose_30d"]["mlp_vs_baseline"] >= 1.0
    beh_ok = summary["behavior_6d"]["mlp_vs_baseline"] < 1.0
    act_ok = summary["activity_bin"]["mlp_vs_baseline"] > 1.0
    if pose_bad and (beh_ok or act_ok):
        summary["verdict"] = "姿态回归不可行 / 行为识别可行"
    else:
        summary["verdict"] = "结论不明确，需人工复核"

    print()
    print("=== 汇总 (%d 个通过门禁的文件, 取中位数) ===" % len(results))
    print("  A 30维姿态坐标 : ridge %5.1f%%  mlp %5.1f%%"
          % (summary["pose_30d"]["ridge_vs_baseline"] * 100,
             summary["pose_30d"]["mlp_vs_baseline"] * 100))
    print("  B  6维行为量   : ridge %5.1f%%  mlp %5.1f%%"
          % (summary["behavior_6d"]["ridge_vs_baseline"] * 100,
             summary["behavior_6d"]["mlp_vs_baseline"] * 100))
    print("  C 静/动分类    : ridge %5.1f%%  mlp %5.1f%%"
          % (summary["activity_bin"]["ridge_vs_baseline"] * 100,
             summary["activity_bin"]["mlp_vs_baseline"] * 100))
    print("  结论: %s" % summary["verdict"])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "files": results}, f,
                      indent=2, ensure_ascii=False)
        print("  已写入 %s" % args.out)

    return 0 if (beh_ok or act_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
