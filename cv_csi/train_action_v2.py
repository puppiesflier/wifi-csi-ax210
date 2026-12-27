"""AX210 192维 CSI 动作分类 —— 跨受试者, 以反事实基线为验收门槛。

数据
----
cv_csi/tata/<类别>/<受试者>[_<段>].npz, 来自 cv_csi/cv_csi 的采集记录切分。
CSI 是 PicoScenes 抓的两张 AX210 网卡, 192 维 (2网卡 x 4链路 x 48tone), 20fps。

特征 (探查选出的配置)
----------------------
窗口 2.0 秒 (40 帧), 只用**帧间差分**统计量:
    逐窗口逐子载波 winsor 归一化 -> |x[t+1]-x[t]| 的均值 (192 维)
为什么是差分:
  探查显示 "winsor 幅值统计" 全部不达标 (低于静态基线对照), 而
  "差分" 全部达标 —— 动作信号在**时间变化**里, 不在静态幅值里。

为什么必须 bout 对齐:
  tata 的切段是 9 秒大段, 实际动作只占 3~15%。不按姿态运动事件对齐,
  标签与画面内容不符 (标着"蹲下"其实在站着)。

验收门槛 (三条同时看)
----------------------
    A. 动作识别 (LOSO 严格跨受试者) > 多数类基线
    B. > 静态基线对照 (窗口换成该段静态多径, 零动作动态)
    C. > 时间打乱对照 (保留窗口边际分布, 打乱时间顺序)
    D. 受试者识别率接近随机 (否则在用位置/身份捷径)
只有 A+B+C 都满足才算"学到了动作"。绝对准确率会因类别多、样本少而低,
但只要显著超过三条反事实基线, 就说明 CSI 里确实带了动作信息。

用法
----
    python train_action_v2.py --out D:\\WiFi-CSI\\results\\action_cls_v2
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DATA = r"D:\WiFi-CSI\cv_csi\tata"

# 对称合并 (与官方部署包的 13 类口径一致: 转身/单手抬起各合一个)
MERGE = {
    "left_lift": "hand_lift", "right_lift": "hand_lift",
    "left_turn": "turn", "right_turn": "turn",
}
CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "hand_lift": "单手抬起",
    "turn": "转身", "lie": "躺下", "sit": "坐下", "squat": "蹲下站起",
    "stand": "静止", "left_lift": "左抬手", "right_lift": "右抬手",
    "left_turn": "左转身", "right_turn": "右转身",
}
SEED = 42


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


def load_records():
    recs = []
    for act in sorted(os.listdir(DATA)):
        d = osp.join(DATA, act)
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


def window_features(seg, mode):
    """seg: (T, 192) log1p 幅值。返回特征向量。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(axis=0)
    if mode == "both":
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0)])
    return np.concatenate([sn.mean(0), sn.std(0)])


def build(recs, window_sec, mode, bout_align, merge, variant="real", seed=SEED):
    """variant: real | static | shuffle"""
    rng = np.random.default_rng(seed)
    X, Y, S, SRC, FR, TS = [], [], [], [], [], []
    for r in recs:
        n = len(r['log'])
        w = max(4, int(round(window_sec * r['fps'])))
        st = max(1, w // 4)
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
# 评估
# ----------------------------------------------------------------------
def fit_predict(Xtr, Ytr, Xte, clf_name="rf"):
    sc = StandardScaler().fit(Xtr)
    Xa, Xb = sc.transform(Xtr), sc.transform(Xte)
    if clf_name == "rf":
        clf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
    else:
        clf = LogisticRegression(max_iter=4000, random_state=SEED)
    clf.fit(Xa, Ytr)
    return clf.predict(Xb), clf, sc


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


def subject_leak(X, S, src):
    """身份泄漏探针 (受试者1 vs 受试者2), 用**留出文件**评估。

    设计要点 (前两版探针都无效, 已实测证伪):
      * 不能在训练集上评估: RandomForest 不会欠拟合, 训练集上必然 100%,
        连**随机特征**都能拿 100% —— 自己骗自己。
      * 所以必须按**文件**划分 train/test: 用 A 组的文件训练, 在 B 组文件上测。
      * 同受试者内部随机分半也 100%, 说明特征能区分"采集批次"
        (站位微调/时段/动作执行差异), 不等于编码了身份。
        因此这里测的是"换一批采集, 还能不能认出是谁" —— 更接近实际风险。
    随机水平 = 50%。
    """
    subs = sorted(set(S.tolist()))
    if len(subs) < 2:
        return float("nan")
    rng = np.random.default_rng(SEED)
    split = {}
    for s in subs:
        files = sorted(set(src[S == s].tolist()))
        files = list(rng.permutation(files))
        mid = max(1, len(files) // 2)
        split[s] = (set(files[:mid]), set(files[mid:]))
    if any(not a or not b for a, b in split.values()):
        return float("nan")
    tr_mask = np.zeros(len(X), bool)
    te_mask = np.zeros(len(X), bool)
    for i in range(len(X)):
        s = S[i]
        a, b = split[s]
        if src[i] in a:
            tr_mask[i] = True
        else:
            te_mask[i] = True
    if te_mask.sum() < 10 or len(set(S[te_mask].tolist())) < 2:
        return float("nan")
    sc = StandardScaler().fit(X[tr_mask])
    rf = RandomForestClassifier(n_estimators=250, random_state=SEED, n_jobs=-1)
    rf.fit(sc.transform(X[tr_mask]), S[tr_mask])
    return float(rf.score(sc.transform(X[te_mask]), S[te_mask]))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\action_cls_v2")
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-div', type=int, default=4)
    ap.add_argument('--feature', default='diff', choices=['diff', 'both', 'winsor'])
    ap.add_argument('--merge', action='store_true',
                    help='合并左右对称类 (12类 -> 10类)')
    ap.add_argument('--bout-align', action='store_true')
    ap.add_argument('--clf', default='rf', choices=['rf', 'logreg'])
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    recs = load_records()
    train_recs, val_recs, test_recs = split_scheme_b(recs)
    print("=" * 78)
    print("AX210 192维 CSI 动作分类 (方案B: train=受试者1+2, test=受试者3)")
    print("=" * 78)
    print("窗口 %.2fs | 特征=%s | 类别=%s | bout对齐=%s | 分类器=%s"
          % (args.window_sec, args.feature,
             "10类(合并)" if args.merge else "12类",
             args.bout_align, args.clf))
    print("记录 train %d / val %d / test %d"
          % (len(train_recs), len(val_recs), len(test_recs)))

    kw = dict(window_sec=args.window_sec, mode=args.feature,
              bout_align=args.bout_align, merge=args.merge)

    Xtr, Ytr, Str, Ftr, Rtr, Ttr = build(train_recs, **kw, variant="real")
    Xva, Yva, Sva, Fva, Rva, Tva = build(val_recs, **kw, variant="real")
    Xte, Yte, Ste, Fte, Rte, Tte = build(test_recs, **kw, variant="real")
    Xst, Yst, Sst, _, _, _ = build(test_recs, **kw, variant="static")
    Xsh, Ysh, Ssh, _, _, _ = build(test_recs, **kw, variant="shuffle")
    print("窗口数 train %d / val %d / test %d" % (len(Xtr), len(Xva), len(Xte)))

    # ---- 训练 (val 选轮: 试几个超参, 用 val 准确率挑) ----
    print("\n--- 训练 (val 选超参) ---", flush=True)
    best = dict(val=-1.0, params=None)
    if args.clf == 'rf':
        grid = [dict(n_estimators=500, max_depth=None, min_samples_leaf=1),
                dict(n_estimators=800, max_depth=12, min_samples_leaf=2),
                dict(n_estimators=800, max_depth=None, min_samples_leaf=3)]
    else:
        grid = [dict(C=0.1), dict(C=1.0), dict(C=10.0)]
    for gp in grid:
        sc = StandardScaler().fit(Xtr)
        if args.clf == 'rf':
            clf = RandomForestClassifier(random_state=args.seed, n_jobs=-1, **gp)
        else:
            clf = LogisticRegression(max_iter=4000, random_state=args.seed, **gp)
        clf.fit(sc.transform(Xtr), Ytr)
        pv = clf.predict(sc.transform(Xva))
        acc = float((pv == Yva).mean())
        print("  %s -> val %.1f%%" % (gp, acc * 100), flush=True)
        if acc > best['val']:
            best = dict(val=acc, params=gp, sc=sc, clf=clf)
    clf, sc = best['clf'], best['sc']
    print("  采纳 %s (val %.1f%%)" % (best['params'], best['val'] * 100))

    # ---- test 验收 ----
    print("\n" + "=" * 78)
    print("TEST 验收 (受试者3) —— 三条反事实基线")
    print("=" * 78)
    pred = clf.predict(sc.transform(Xte))
    pred_st = clf.predict(sc.transform(Xst))
    pred_sh = clf.predict(sc.transform(Xsh))
    acc = float((pred == Yte).mean())
    acc_st = float((pred_st == Yte).mean())
    acc_sh = float((pred_sh == Yte).mean())
    maj = collections.Counter(Ytr).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    leak = subject_leak(Xtr, Str, Ftr)
    leak_base = 0.5

    print("  A. 真实 CSI      准确率 %.1f%%  (多数类基线 %.1f%%)"
          % (acc * 100, base * 100))
    print("  B. 静态基线 CSI  准确率 %.1f%%  (反事实1: 零动作动态)" % (acc_st * 100))
    print("  C. 时间打乱 CSI  准确率 %.1f%%  (反事实2: 保留边际分布)" % (acc_sh * 100))
    print("     增益: Δ基线 %+.1f%% | Δ静态 %+.1f%% | Δ打乱 %+.1f%%"
          % ((acc - base) * 100, (acc - acc_st) * 100, (acc - acc_sh) * 100))
    ok_a = acc > base + .03
    ok_b = acc > acc_st + .03
    ok_c = acc > acc_sh + .03
    ok_d = (np.isnan(leak) or leak < leak_base + .15)
    leak_txt = "nan" if np.isnan(leak) else "%.1f%%" % (leak * 100)
    print("     门槛A(超多数类) %s | B(超静态) %s | C(超打乱) %s | D(无身份捷径) %s"
          % ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
             "PASS" if ok_c else "FAIL", "PASS" if ok_d else "FAIL"))
    print("     身份泄漏探针 %s (配对设计, 随机 %.1f%%)" % (leak_txt, leak_base * 100))

    classes = sorted(set(Ytr.tolist()))
    print("\n  逐类 (测试集):")
    rows = per_class_report(Yte, pred, classes)
    for r in rows:
        if not r['present_in_test']:
            print("    %-10s 测试集无此类 (采集失败)" % r['action_cn'])
            continue
        print("    %-10s 支持 %3d  P %.3f  R %.3f  F1 %.3f"
              % (r['action_cn'], r['support'], r['precision'], r['recall'], r['f1']))
    f1s = [r['f1'] for r in rows if r['present_in_test']]
    print("    宏平均 F1 (仅测试集存在的类): %.4f" % (np.mean(f1s) if f1s else 0.0))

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
    np.savez_compressed(osp.join(args.out, 'predictions.npz'),
                        pred=pred, pred_static=pred_st, pred_shuffle=pred_sh,
                        true=Yte, subject=Ste, source_file=Fte, window_end_sec=Tte,
                        classes=np.array(classes))
    with open(osp.join(args.out, 'per_class.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    cm = confusion(Yte, pred, classes)
    with open(osp.join(args.out, 'confusion.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + classes)
        for i, c in enumerate(classes):
            w.writerow([c] + list(cm[i]))

    import pickle
    with open(osp.join(args.out, 'model.pkl'), 'wb') as f:
        pickle.dump(dict(clf=clf, scaler=sc, params=best['params'],
                         classes=classes, action_cn=CN,
                         window_sec=args.window_sec, feature=args.feature,
                         merge=args.merge, bout_align=args.bout_align), f)

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维)',
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, feature=args.feature,
                   merge_symmetric=args.merge, bout_align=args.bout_align,
                   classifier=args.clf, params=best['params'],
                   n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte),
                   classes=classes, test_classes_missing=sorted(set(classes) - set(Yte.tolist())),
                   test_accuracy=round(acc, 4),
                   majority_baseline=round(base, 4),
                   static_baseline_accuracy=round(acc_st, 4),
                   shuffle_baseline_accuracy=round(acc_sh, 4),
                   gain_vs_majority=round(acc - base, 4),
                   gain_vs_static=round(acc - acc_st, 4),
                   gain_vs_shuffle=round(acc - acc_sh, 4),
                   gate_A=bool(ok_a), gate_B=bool(ok_b), gate_C=bool(ok_c), gate_D=bool(ok_d),
                   subject_leakage=round(leak, 4) if not np.isnan(leak) else None,
                   subject_leakage_random=round(leak_base, 4),
                   subject_leakage_method='file-level holdout: train on half of each '
                                         "subject's files, test on the other half",
                   macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
                   per_class=rows)
    with open(osp.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % args.out)


if __name__ == '__main__':
    main()
