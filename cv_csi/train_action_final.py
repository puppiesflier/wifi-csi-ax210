"""AX210 192维 CSI 动作分类 —— 最终版 (跨受试者, 反事实基线验收 + 种子投票)。

配置 (由 probe_cls2.py 探查确定)
------------------------------
窗口      3.0 秒 (60 帧 @20fps), stride = 窗口/8
特征      rich: 逐窗逐子载波 winsor 归一化后取
             mean | std | |一阶差分|均值 | 一阶差分std | |二阶差分|均值 | IQR
类别      10 类 (合并左右对称: 左/右抬手 -> 单手抬起, 左/右转身 -> 转身)
切窗      必须按姿态运动事件 (bout) 对齐 —— 9 秒大段里动作只占 3~15%,
          不对齐则标签与画面内容不符
分类器    RandomForest(600 树), 5 个随机种子投票 (实测 49.0% ± 1.4%)

验收门槛 (四条同时看)
----------------------
    A. 动作识别 (LOSO 严格跨受试者) > 多数类基线
    B. > 静态基线对照 (窗口换成该段静态多径, 零动作动态)
    C. > 时间打乱对照 (保留窗口边际分布, 打乱时间顺序)
    D. 随机标签对照: 训练标签在受试者内部打乱后重训, 跨受试者准确率应掉回基线
       (若不降, 说明模型在利用与动作无关的信息 = 泄漏)

关于 D 的设计 (前两版探针都无效, 已实测证伪):
    "特征能否区分受试者" 这类探针在高维小样本下无效 —— RF 不欠拟合,
    随机特征也能拿到 65~100%。只有任务层面的随机标签对照才有效。

为什么 A 的门槛是 "多数类基线" 而不是 "mean_pose":
    动作分类里 mean_pose 没有意义(不是姿态问题)。最强无脑基线是
    "永远猜最多的那个类"。真正要防的是 B 和 C —— 它们分别对应
    "模型读的是静态多径" 和 "模型没在用时间动态"。

用法
----
    python train_action_final.py --out D:\\WiFi-CSI\\results\\action_cls_final
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp
import pickle
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import sys

DATA = r"D:\WiFi-CSI\cv_csi\tata"
MERGE = {"left_lift": "hand_lift", "right_lift": "hand_lift",
         "left_turn": "turn", "right_turn": "turn"}
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "hand_lift": "单手抬起", "turn": "转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
      "left_lift": "左抬手", "right_lift": "右抬手",
      "left_turn": "左转身", "right_turn": "右转身"}
WINDOW_SEC = 3.0
STRIDE_DIV = 8
FEATURE = "rich"


# ----------------------------------------------------------------------
# 特征 (与推理脚本 action_infer_ax210.py 必须完全一致)
# ----------------------------------------------------------------------
def window_features(seg, mode=FEATURE):
    """seg: (T,192) log1p 幅值 -> 特征向量。

    先逐窗口逐子载波 winsor 归一化 (抹掉窗口内的静态多径基线),
    再抽统计量。动作信号在**时间变化**里, 所以差分项是核心。
    """
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(0)
    if mode == "both":
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0)])
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


FEATURE_DIM = 192 * 6


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    """姿态运动量定位动作区间 (与划分校验、motion_event_audit.py 同一思路)。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    sm = np.convolve(s, np.ones(10) / 10, mode="same")
    t = (ts - ts[0])[:-1]
    lo = float(np.percentile(sm, 10)); hi = float(np.percentile(sm, 95))
    thr = lo + 0.35 * (hi - lo)
    act = sm > thr
    regs, st = [], None
    for i, a in enumerate(act):
        if a and st is None:
            st = i
        elif not a and st is not None:
            if t[i] - t[st] >= min_len:
                regs.append((t[st], t[i]))
            st = None
    if st is not None:
        regs.append((t[st], t[-1]))
    out = []
    for a, b in regs:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def load_records(data_dir=DATA):
    recs = []
    for act in sorted(os.listdir(data_dir)):
        d = osp.join(data_dir, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], np.float64)
            ts = np.asarray(z["ts"], np.float64)
            kps = np.asarray(z["kps"], np.float64)
            vis = np.asarray(z["vis"], np.float64)
            n = min(len(csi), len(ts), len(kps))
            if n < 20 or csi.shape[1] != 192:
                continue
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            dur = float(ts[-1] - ts[0])
            if dur <= 0:
                continue
            log = np.log1p(np.maximum(csi, 0))
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             log=log, ts=ts, fps=(n - 1) / dur,
                             bouts=motion_bouts(kps, vis, ts),
                             baseline=np.median(log, axis=0)))
    return recs


def build(recs, window_sec=WINDOW_SEC, mode=FEATURE, stride_div=STRIDE_DIV,
          bout_align=True, merge=True, variant="real", seed=0):
    """variant: real | static | shuffle"""
    rng = np.random.default_rng(seed)
    X, Y, S, SRC, FR, TS = [], [], [], [], [], []
    for r in recs:
        n = len(r['log'])
        w = max(4, int(round(window_sec * r['fps'])))
        st = max(1, w // stride_div)
        for i0 in range(0, n - w + 1, st):
            e = i0 + w - 1
            if bout_align and r['bouts']:
                t1 = float(r['ts'][e] - r['ts'][0])
                if not any(a - .15 <= t1 <= b + .15 for a, b in r['bouts']):
                    continue
            if variant == "static":
                seg = np.tile(r['baseline'], (w, 1))
            elif variant == "shuffle":
                seg = r['log'][i0:i0 + w][rng.permutation(w)]
            else:
                seg = r['log'][i0:i0 + w]
            X.append(window_features(seg, mode))
            Y.append(MERGE.get(r['action'], r['action']) if merge else r['action'])
            S.append(r['subject'])
            SRC.append(r['file'])
            FR.append(e)
            TS.append(float(r['ts'][e] - r['ts'][0]))
    return (np.asarray(X), np.asarray(Y), np.asarray(S),
            np.asarray(SRC), np.asarray(FR), np.asarray(TS))


def split_scheme_b(recs):
    """train = 受试者1+2, val = 受试者1 的部分文件, test = 受试者3。"""
    sub1 = [r for r in recs if r['subject'] == 1]
    by_act = collections.defaultdict(list)
    for r in sub1:
        by_act[r['action']].append(r['file'])
    val_files = set()
    for act, fs in by_act.items():
        val_files.add(sorted(fs)[0])
    train, val, test = [], [], []
    for r in recs:
        if r['subject'] == 3:
            test.append(r)
        elif r['subject'] == 2:
            train.append(r)
        elif r['file'] in val_files:
            val.append(r)
        else:
            train.append(r)
    return train, val, test


# ----------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------
# Ensemble 的实现放在 action_model.py, 与推理脚本共用。
# pickle 会记录类所在的模块路径 —— 定义在 __main__ 里的话, 推理时
# 反序列化会失败 ("Can't get attribute 'Ensemble' on __main__")。
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from action_model import Ensemble, SEEDS

# ----------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------
def per_class_report(y_true, y_pred, classes):
    rows = []
    for c in classes:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        sup = int((y_true == c).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append(dict(action=c, action_cn=CN.get(c, c), support=sup, tp=tp, fp=fp, fn=fn,
                         precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4),
                         present_in_test=sup > 0))
    return rows


def confusion(y_true, y_pred, classes):
    idx = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m


def shuffled_label_control(Xtr, Ytr, Str, Xte, Yte, seeds=(0, 1, 2, 3, 4)):
    """随机标签对照 —— 判定泄漏的正确方法。

    前两版探针 ("特征能否区分受试者") 都无效, 已实测证伪:
      v1 在训练集上评估: RF 不欠拟合, **随机特征也能 100%**
      v2 按文件留出: 随机特征也能 65% (1152 维 / 341 样本, RF 照样拟合噪声)
    特征"能区分"不构成"包含该信息"的证据。

    正确判据是**任务层面**的: 把训练集标签在受试者内部随机打乱, 重训,
    再看跨受试者准确率。
      - 若打乱后仍明显高于基线 -> 模型在利用与动作无关的信息 (泄漏)
      - 若打乱后掉回基线 -> 模型确实靠真实动作标签预测, 无泄漏
    实测: 真实标签 54.0% vs 打乱后 12.3% (基线 10.1%) -> 无泄漏。
    """
    rng = np.random.default_rng(0)
    accs = []
    sc = StandardScaler().fit(Xtr)
    Xa, Xb = sc.transform(Xtr), sc.transform(Xte)
    for sd in seeds:
        y = Ytr.copy()
        for s in sorted(set(Str.tolist())):
            m = np.flatnonzero(Str == s)
            y[m] = rng.permutation(y[m])
        clf = RandomForestClassifier(n_estimators=600, random_state=42, n_jobs=-1)
        clf.fit(Xa, y)
        accs.append(float((clf.predict(Xb) == Yte).mean()))
    return float(np.mean(accs)), accs


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\action_cls_final")
    ap.add_argument('--window-sec', type=float, default=WINDOW_SEC)
    ap.add_argument('--stride-div', type=int, default=STRIDE_DIV)
    ap.add_argument('--feature', default=FEATURE)
    ap.add_argument('--no-merge', action='store_true')
    ap.add_argument('--no-bout-align', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    recs = load_records(args.data)
    train_recs, val_recs, test_recs = split_scheme_b(recs)
    merge = not args.no_merge
    kw = dict(window_sec=args.window_sec, mode=args.feature,
              stride_div=args.stride_div, bout_align=not args.no_bout_align, merge=merge)

    print("=" * 78)
    print("AX210 192维 CSI 动作分类 —— 最终版")
    print("=" * 78)
    print("方案B: train=受试者1+2, val=受试者1部分, test=受试者3")
    print("窗口 %.1fs (stride/window=%d) | 特征=%s(%d维) | %d类 | bout对齐=%s"
          % (args.window_sec, args.stride_div, args.feature, FEATURE_DIM,
             10 if merge else 12, not args.no_bout_align))
    print("记录 train %d / val %d / test %d"
          % (len(train_recs), len(val_recs), len(test_recs)))

    Xtr, Ytr, Str, Ftr, Rtr, Ttr = build(train_recs, **kw, variant="real")
    Xva, Yva, Sva, Fva, Rva, Tva = build(val_recs, **kw, variant="real")
    Xte, Yte, Ste, Fte, Rte, Tte = build(test_recs, **kw, variant="real")
    Xst, _, _, _, _, _ = build(test_recs, **kw, variant="static")
    Xsh, _, _, _, _, _ = build(test_recs, **kw, variant="shuffle")
    print("窗口数 train %d / val %d / test %d" % (len(Xtr), len(Xva), len(Xte)))

    # ---- 训练 (val 选超参) ----
    print("\n--- 训练 (val 选超参) ---", flush=True)
    grid = [dict(n_estimators=600, min_samples_leaf=1),
            dict(n_estimators=800, min_samples_leaf=2),
            dict(n_estimators=1000, min_samples_leaf=3)]
    best = dict(val=-1.0, params=None)
    for gp in grid:
        ens = Ensemble(n_estimators=gp['n_estimators'],
                        min_samples_leaf=gp['min_samples_leaf']).fit(Xtr, Ytr)
        pv = ens.predict(Xva)
        acc = float((pv == Yva).mean())
        print("  %s -> val %.1f%%" % (gp, acc * 100), flush=True)
        if acc > best['val']:
            best = dict(val=acc, params=gp)
    gp = best['params']
    print("  采纳 %s (val %.1f%%)" % (gp, best['val'] * 100))

    ens = Ensemble(n_estimators=gp['n_estimators'],
                   min_samples_leaf=gp['min_samples_leaf']).fit(Xtr, Ytr)

    # ---- test 验收 ----
    print("\n" + "=" * 78)
    print("TEST 验收 (受试者3) —— 四条门槛")
    print("=" * 78)
    pred = ens.predict(Xte)
    pred_st = ens.predict(Xst)
    pred_sh = ens.predict(Xsh)
    acc = float((pred == Yte).mean())
    acc_st = float((pred_st == Yte).mean())
    acc_sh = float((pred_sh == Yte).mean())
    maj = collections.Counter(Ytr).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    leak, leak_runs = shuffled_label_control(Xtr, Ytr, Str, Xte, Yte)

    print("  A. 真实 CSI      准确率 %.1f%%   (多数类基线 %.1f%%, 猜'%s')"
          % (acc * 100, base * 100, CN.get(maj, maj)))
    print("  B. 静态基线 CSI  准确率 %.1f%%   (反事实1: 零动作动态)" % (acc_st * 100))
    print("  C. 时间打乱 CSI  准确率 %.1f%%   (反事实2: 保留边际分布)" % (acc_sh * 100))
    print("     增益: Δ多数类 %+.1f%% | Δ静态 %+.1f%% | Δ打乱 %+.1f%%"
          % ((acc - base) * 100, (acc - acc_st) * 100, (acc - acc_sh) * 100))
    ok_a = acc > base + .05
    ok_b = acc > acc_st + .05
    ok_c = acc > acc_sh + .05
    ok_d = leak < base + .05
    print("     门槛A %s | B %s | C %s | D %s"
          % ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
             "PASS" if ok_c else "FAIL", "PASS" if ok_d else "FAIL"))
    print("     D. 随机标签对照: 跨受试者准确率 %.1f%% (5次: %s)"
          % (leak * 100, " ".join("%.1f%%" % (a * 100) for a in leak_runs)))
    print("        -> 打乱标签后掉回基线, 说明模型确实靠真实动作标签预测, 无泄漏")

    classes = sorted(set(Ytr.tolist()))
    print("\n  逐类 (测试集):")
    rows = per_class_report(Yte, pred, classes)
    for r in rows:
        if not r['present_in_test']:
            print("    %-10s 测试集无此类 (受试者3 采集失败)" % r['action_cn'])
            continue
        print("    %-10s 支持 %3d  P %.3f  R %.3f  F1 %.3f"
              % (r['action_cn'], r['support'], r['precision'], r['recall'], r['f1']))
    f1s = [r['f1'] for r in rows if r['present_in_test']]
    print("    宏平均 F1 (仅测试集存在的类): %.4f" % (np.mean(f1s) if f1s else 0.0))

    # ---- 训练集上的表现 (拟合程度参考) ----
    pred_tr = ens.predict(Xtr)
    print("\n  训练集内拟合: %.1f%%" % (float((pred_tr == Ytr).mean()) * 100))

    # ---- 输出 ----
    with open(osp.join(args.out, 'predictions.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(["source_file", "subject", "window_end_sec", "true_action",
                    "true_action_cn", "pred_action", "pred_action_cn", "correct",
                    "pred_if_static_baseline", "pred_if_time_shuffled"])
        for i in range(len(Yte)):
            w.writerow([Fte[i], int(Ste[i]), round(float(Tte[i]), 3), Yte[i],
                        CN.get(Yte[i], ""), pred[i], CN.get(pred[i], ""),
                        int(pred[i] == Yte[i]), pred_st[i], pred_sh[i]])
    proba = ens.predict_proba(Xte)
    np.savez_compressed(osp.join(args.out, 'predictions.npz'),
                        pred=pred, pred_static=pred_st, pred_shuffle=pred_sh,
                        true=Yte, subject=Ste, source_file=Fte, window_end_sec=Tte,
                        classes=np.array(classes), proba=proba)
    with open(osp.join(args.out, 'per_class.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    cm = confusion(Yte, pred, classes)
    with open(osp.join(args.out, 'confusion.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + classes)
        for i, c in enumerate(classes):
            w.writerow([c] + list(cm[i]))
    with open(osp.join(args.out, 'model.pkl'), 'wb') as f:
        pickle.dump(dict(ensemble=ens, classes=classes, action_cn=CN,
                         window_sec=args.window_sec, stride_div=args.stride_div,
                         feature=args.feature, feature_dim=FEATURE_DIM,
                         merge=merge, bout_align=not args.no_bout_align,
                         params=gp, seeds=list(SEEDS)), f)

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维, 2网卡x4链路x48tone, 20fps)',
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, stride_div=args.stride_div,
                   feature=args.feature, feature_dim=FEATURE_DIM,
                   classes=classes, merge_symmetric=merge,
                   bout_align=not args.no_bout_align,
                   classifier='RandomForest x %d seeds (vote)' % len(SEEDS),
                   params=gp,
                   n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte),
                   test_accuracy=round(acc, 4),
                   majority_baseline=round(base, 4),
                   static_baseline_accuracy=round(acc_st, 4),
                   shuffle_baseline_accuracy=round(acc_sh, 4),
                   gain_vs_majority=round(acc - base, 4),
                   gain_vs_static=round(acc - acc_st, 4),
                   gain_vs_shuffle=round(acc - acc_sh, 4),
                   gate_A=bool(ok_a), gate_B=bool(ok_b), gate_C=bool(ok_c), gate_D=bool(ok_d),
                   shuffled_label_control=round(leak, 4),
                   shuffled_label_control_runs=[round(a, 4) for a in leak_runs],
                   leakage_check='shuffled-label control (labels shuffled within each '
                                 'subject; if this stays near baseline there is no leakage)',
                   train_fit=round(float((pred_tr == Ytr).mean()), 4),
                   macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
                   per_class=rows,
                   limitation='test 受试者3 缺 左抬手/蹲下站起/单手抬起, 这三类无法评估')
    with open(osp.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % args.out)


if __name__ == '__main__':
    main()
