"""在 cv_csi/tata 上训练动作分类模型 (AX210 192维 CSI), 按受试者划分, 输出预测结果。

数据
----
tata/<类别>/<受试者目录>[_<段号>].npz, 来自 cv_csi/cv_csi 的采集记录切分。
CSI 是 PicoScenes 抓的两张 AX210 网卡, 192 维 (2 网卡 x 96), 20fps。
与官方 WiFlow 的 540 维 / 部署包的 240 维都不同, 因此**不使用预训练主干**,
从零训练分类器。

特征
----
逐窗口"自归一化"(减自身均值、除以自身标准差) 再抽 3 组统计量:
    mean(192) | std(192) | 相邻帧绝对差均值(192)   -> 576 维
自归一化是跨受试者泛化的关键: 消掉站位/体型造成的个体级绝对偏移。
窗口内做归一化, 部署时天然可行, 不需要全局统计量。

划分
----
方案A: train=受试者2, val=受试者1, test=受试者3
方案B: train=受试者1+2, val=受试者1(从train里留出), test=受试者3
       -> 方案B 的 train/test 有受试者3 的重叠? 不: train 只有 1+2, test 只有 3。
          val 从 train 的受试者1 中按文件切出, 保证 train 仍覆盖受试者2。

输出
----
<out>/<scheme>/
    predictions.csv       每个测试窗口一行: 文件/时间/真实/预测/是否正确
    predictions.npz       同样的预测结果 (数组形式)
    per_class.csv         逐类 P/R/F1/支持数
    confusion.csv         混淆矩阵
    model.pth             最优模型权重 (torch)
    summary.json          总体指标
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp

import numpy as np

DATA = r"D:\WiFi-CSI\cv_csi\tata"
ACTIONS = [
    "bend", "both_lift", "front_walk", "left_and_right_walk", "left_lift",
    "left_turn", "lie", "right_lift", "right_turn", "sit", "squat", "stand",
]
ACTION_CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "left_lift": "左抬手", "left_turn": "左转身",
    "lie": "躺下", "right_lift": "右抬手", "right_turn": "右转身",
    "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
}
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}

WINDOW_SEC = 6.0
STRIDE_SEC = 1.0
SEED = 42


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def load_records(data_dir):
    recs = []
    for act in sorted(os.listdir(data_dir)):
        d = osp.join(data_dir, act)
        if not osp.isdir(d) or act not in ACTION_ID:
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], dtype=np.float32)
            ts = np.asarray(z["ts"], dtype=np.float64)
            n = min(len(csi), len(ts))
            if n < 10:
                continue
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             csi=csi[:n], ts=ts[:n]))
    return recs


def build_windows(recs, window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC):
    """切窗 + 抽特征。返回 X, y, subject, file, t_start。"""
    X, Y, S, FL, TS = [], [], [], [], []
    for r in recs:
        csi, ts = r["csi"], r["ts"]
        T = len(csi)
        t = ts - ts[0]
        dur = float(t[-1])
        if dur <= 0:
            continue
        fps = (T - 1) / dur
        win = max(4, int(round(window_sec * fps)))
        stride = max(1, int(round(stride_sec * fps)))
        lo = csi.min(axis=0)
        hi = csi.max(axis=0)
        span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
        amp = (csi - lo) / span
        for i0 in range(0, T - win + 1, stride):
            seg = amp[i0:i0 + win]
            sn = (seg - seg.mean(axis=0)) / (seg.std(axis=0) + 1e-6)
            f = np.concatenate([sn.mean(axis=0), sn.std(axis=0),
                                np.abs(np.diff(sn, axis=0)).mean(axis=0)])
            X.append(f)
            Y.append(r["action"])
            S.append(r["subject"])
            FL.append(r["file"])
            TS.append(float(t[i0]))
    return (np.asarray(X, dtype=np.float32), np.asarray(Y), np.asarray(S),
            np.asarray(FL), np.asarray(TS))


# ----------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------
def make_mlp(n_in, n_out, seed=SEED):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(n_in, 256), torch.nn.ReLU(), torch.nn.Dropout(0.3),
        torch.nn.Linear(256, 128), torch.nn.ReLU(), torch.nn.Dropout(0.3),
        torch.nn.Linear(128, n_out),
    )


def train_mlp(Xtr, Ytr, Xva, Yva, epochs=80, lr=1e-3, seed=SEED, batch=64):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_mlp(Xtr.shape[1], len(ACTIONS), seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ds = torch.utils.data.TensorDataset(
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(Ytr, dtype=torch.long))
    ld = torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    best = dict(acc=-1.0, ep=0, state=None)
    for ep in range(1, epochs + 1):
        net.train()
        for x, y in ld:
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(net(x), y).backward()
            opt.step()
        if Xva is not None and len(Xva):
            net.eval()
            with torch.no_grad():
                pv = net(torch.tensor(Xva, dtype=torch.float32)).argmax(1).numpy()
            acc = float((pv == Yva).mean())
            if acc > best["acc"]:
                best = dict(acc=acc, ep=ep,
                            state={k: v.clone() for k, v in net.state_dict().items()})
    if best["state"] is not None:
        net.load_state_dict(best["state"])
    return net, best


# ----------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------
def per_class_report(y_true, y_pred, actions):
    rows = []
    for a in actions:
        tp = int(((y_true == a) & (y_pred == a)).sum())
        fp = int(((y_true != a) & (y_pred == a)).sum())
        fn = int(((y_true == a) & (y_pred != a)).sum())
        support = int((y_true == a).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(dict(action=a, action_cn=ACTION_CN.get(a, a), support=support,
                         tp=tp, fp=fp, fn=fn, precision=round(prec, 4),
                         recall=round(rec, 4), f1=round(f1, 4),
                         present_in_test=support > 0))
    return rows


def confusion_matrix(y_true, y_pred, actions):
    idx = {a: i for i, a in enumerate(actions)}
    m = np.zeros((len(actions), len(actions)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m


def majority_baseline(y_train, y_test):
    maj = collections.Counter(y_train).most_common(1)[0][0]
    return float((y_test == maj).mean()), maj


# ----------------------------------------------------------------------
# 划分
# ----------------------------------------------------------------------
def split_a(Y, S, FL):
    """方案A: train=受试者2, val=受试者1, test=受试者3"""
    tr = S == 2
    va = S == 1
    te = S == 3
    return tr, va, te


def split_b(Y, S, FL):
    """方案B: train=受试者1+2, val=受试者1 的部分文件, test=受试者3

    val 从受试者1 的文件里取, train 保留受试者1 的其余文件 + 受试者2 全部,
    保证 train 仍完整覆盖受试者2(12 类齐全)。
    """
    sub1_files = sorted(set(FL[S == 1].tolist()))
    # 受试者1 的文件按类别轮转, 每类取一个做 val
    by_act = collections.defaultdict(list)
    for f in sub1_files:
        by_act[f.split("_")[0].rstrip("0123456789") or f].append(f)
    val_files = set()
    for act, fs in by_act.items():
        val_files.add(sorted(fs)[0])
    val = np.array([f in val_files for f in FL]) & (S == 1)
    tr = (S == 2) | ((S == 1) & ~val)
    te = S == 3
    return tr, val, te


SPLITS = {"A": split_a, "B": split_b}
SPLIT_DESC = {
    "A": "train=受试者2, val=受试者1, test=受试者3 (三人互斥, 纯跨人评估)",
    "B": "train=受试者1+2, val=受试者1 的部分文件, test=受试者3 (train/test 仍互斥)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=r"D:\WiFi-CSI\cv_csi\train_results")
    ap.add_argument("--schemes", nargs="*", default=["A", "B"])
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    recs = load_records(args.data)
    X, Y, S, FL, TS = build_windows(recs)
    yi = np.array([ACTION_ID[a] for a in Y])
    print("数据: %d 份记录 -> %d 窗口, 特征维度 %d" % (len(recs), len(X), X.shape[1]))
    print("类别: %d 类, 窗口数 %s\n" % (len(ACTIONS), dict(collections.Counter(Y))))

    summary_all = {}
    for scheme in args.schemes:
        tr, va, te = SPLITS[scheme](Y, S, FL)
        out_dir = osp.join(args.out, "scheme_" + scheme)
        os.makedirs(out_dir, exist_ok=True)
        print("=" * 78)
        print("方案%s: %s" % (scheme, SPLIT_DESC[scheme]))
        print("=" * 78)
        print("train %d 窗 / %d 类 | val %d 窗 | test %d 窗 / %d 类"
              % (tr.sum(), len(set(Y[tr])), va.sum(), te.sum(), len(set(Y[te]))))

        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xn = (X - mu) / sd

        # --- MLP (torch) ---
        net, best = train_mlp(Xn[tr], yi[tr], Xn[va], yi[va], epochs=args.epochs)
        net.eval()
        with torch.no_grad():
            pt = net(torch.tensor(Xn[te], dtype=torch.float32)).argmax(1).numpy()
        pred_mlp = np.array([ACTIONS[i] for i in pt])
        acc_mlp = float((pred_mlp == Y[te]).mean())

        # --- RandomForest (对照) ---
        rf = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)
        rf.fit(Xn[tr], Y[tr])
        pred_rf = rf.predict(Xn[te])
        acc_rf = float((pred_rf == Y[te]).mean())

        # --- LogReg (对照) ---
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=4000, random_state=SEED)
        lr.fit(Xn[tr], Y[tr])
        pred_lr = lr.predict(Xn[te])
        acc_lr = float((pred_lr == Y[te]).mean())

        base, maj = majority_baseline(Y[tr], Y[te])
        print("\n测试集多数类基线 (%s): %.2f%%" % (maj, base * 100))
        print("MLP      test 准确率 %.2f%%  (val %.2f%% @ep%d)" % (acc_mlp * 100, best["acc"] * 100, best["ep"]))
        print("RandomForest test 准确率 %.2f%%" % (acc_rf * 100))
        print("LogReg   test 准确率 %.2f%%" % (acc_lr * 100))

        # 以 MLP 为主模型输出预测
        final_pred = pred_mlp
        torch.save({"state_dict": net.state_dict(), "actions": ACTIONS,
                    "action_cn": ACTION_CN, "mu": mu, "sd": sd,
                    "window_sec": WINDOW_SEC, "stride_sec": STRIDE_SEC,
                    "feature": "selfnorm_stat", "val_acc": best["acc"],
                    "best_epoch": best["ep"], "scheme": scheme},
                   osp.join(out_dir, "model.pth"))

        # 逐窗口预测
        te_idx = np.flatnonzero(te)
        with open(osp.join(out_dir, "predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source_file", "subject", "window_start_sec", "true_action",
                        "true_action_cn", "pred_action", "pred_action_cn", "correct"])
            for k, i in enumerate(te_idx):
                w.writerow([FL[i], int(S[i]), round(float(TS[i]), 3), Y[i],
                            ACTION_CN.get(Y[i], ""), final_pred[k],
                            ACTION_CN.get(final_pred[k], ""),
                            int(final_pred[k] == Y[i])])
        np.savez_compressed(
            osp.join(out_dir, "predictions.npz"),
            pred=np.array([ACTION_ID[a] for a in final_pred]),
            pred_name=final_pred, true=yi[te], true_name=Y[te],
            subject=S[te], source_file=FL[te], window_start_sec=TS[te],
            actions=np.array(ACTIONS), pred_rf=pred_rf, pred_lr=pred_lr)

        # 逐类报告
        rows = per_class_report(Y[te], final_pred, ACTIONS)
        with open(osp.join(out_dir, "per_class.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print("\n逐类表现 (MLP):")
        for r in rows:
            if not r["present_in_test"]:
                print("  %-20s 测试集无此类 (采集失败)" % r["action_cn"])
                continue
            print("  %-10s 支持 %3d  P %.3f  R %.3f  F1 %.3f"
                  % (r["action_cn"], r["support"], r["precision"], r["recall"], r["f1"]))
        f1s = [r["f1"] for r in rows if r["present_in_test"]]
        print("  宏平均 F1 (仅测试集存在的类): %.4f" % (np.mean(f1s) if f1s else 0.0))

        cm = confusion_matrix(Y[te], final_pred, ACTIONS)
        with open(osp.join(out_dir, "confusion.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + ACTIONS)
            for i, a in enumerate(ACTIONS):
                w.writerow([a] + list(cm[i]))

        s = dict(scheme=scheme, description=SPLIT_DESC[scheme],
                 n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                 test_classes_present=sorted(set(Y[te].tolist())),
                 test_classes_missing=sorted(set(ACTIONS) - set(Y[te].tolist())),
                 majority_baseline_acc=round(base, 4),
                 mlp_test_acc=round(acc_mlp, 4), mlp_val_acc=round(best["acc"], 4),
                 mlp_best_epoch=best["ep"],
                 rf_test_acc=round(acc_rf, 4), logreg_test_acc=round(acc_lr, 4),
                 macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
                 feature="selfnorm_stat(576d)", window_sec=WINDOW_SEC,
                 stride_sec=STRIDE_SEC, seed=SEED)
        with open(osp.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=2)
        summary_all[scheme] = s
        print("\n输出 -> %s\n" % out_dir)

    with open(osp.join(args.out, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(summary_all, f, ensure_ascii=False, indent=2)
    print("=" * 78)
    print("两方案汇总")
    print("=" * 78)
    print("%-8s %10s %10s %10s %10s %10s" % ("方案", "基线", "MLP", "RF", "LogReg", "宏F1"))
    for k, s in summary_all.items():
        print("%-8s %9.2f%% %9.2f%% %9.2f%% %9.2f%% %9.4f"
              % (k, s["majority_baseline_acc"] * 100, s["mlp_test_acc"] * 100,
                 s["rf_test_acc"] * 100, s["logreg_test_acc"] * 100, s["macro_f1"]))


if __name__ == "__main__":
    main()
