"""验证老师建议的"离散状态分类"路线是否可行。

老师建议: "将连续姿态识别转化为离散状态分类问题(如站起、坐下、跌倒、走动)"
以及 "结合不同空间位置的CSI热力图差异, 将空间自由度纳入识别特征"

对应的两个可测问题:
  Q1. 现有 2D 标签里, 有没有一个**尺度无关、视角鲁棒**的量能区分状态?
      -> 躯干倾角 (torso angle): 颈部到骨盆的向量与竖直方向的夹角
         站立 ~90deg, 躺下 ~0deg。这是 2D 归一化坐标里少数几个
         不受"人站在画面哪里"影响的量。
  Q2. CSI 能不能预测这个量? 能不能预测**绝对位置**?
      -> 前者决定"离散状态分类"能不能做
      -> 后者决定"空间自由度"能不能作为特征 (老师建议的第二条)

顺带量化 subject_leakage 的来源: 如果同一个人每次站在画面同一位置,
那么"位置"就等价于"人", 之前的动作分类准确率里有一部分是在认人。
"""
import collections
import json
import os
import os.path as osp
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, ACTION_CN

np.set_printoptions(precision=3, suppress=True)


def torso_angle(kps):
    """躯干倾角 (度): 0=水平躺下, 90=直立。kps (N,15,2)。"""
    neck = kps[:, 0]      # Neck
    pelvis = kps[:, 8]    # Pelvis
    v = neck - pelvis
    ang = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
    return np.abs(ang)


def main():
    recs = load_records(source="20fps", feature="mag")
    print("记录 %d 条 (段级)" % len(recs))

    # ---------- Q0: 位置是否等价于"人" ----------
    print("\n" + "=" * 84)
    print("Q0. 绝对位置: 同一个人内部 vs 不同人之间")
    print("=" * 84)
    pos = collections.defaultdict(list)   # subject -> [(midhip_x, midhip_y)]
    for r in recs:
        k = r['original_kps']
        m = r['label_mask']
        for i in range(len(k)):
            if m[i].all():
                pos[r['subject']].append(k[i, 8])   # Pelvis
    print("%-10s %6s %12s %12s %12s" % ("受试者", "帧数", "Pelvis_x均值", "Pelvis_y均值", "位置标准差"))
    cent = {}
    for s in sorted(pos):
        a = np.asarray(pos[s])
        cent[s] = a.mean(axis=0)
        print("%-10d %6d %12.4f %12.4f %12.4f"
              % (s, len(a), a[:, 0].mean(), a[:, 1].mean(),
                 np.linalg.norm(a - a.mean(axis=0), axis=1).mean()))
    if len(cent) >= 2:
        print("\n不同受试者骨盆位置间距:")
        ks = sorted(cent)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                print("  %d vs %d : %.4f" % (ks[i], ks[j],
                                             np.linalg.norm(cent[ks[i]] - cent[ks[j]])))
        within = np.mean([np.linalg.norm(np.asarray(pos[s]) - cent[s], axis=1).mean()
                           for s in cent])
        between = np.mean([np.linalg.norm(cent[a] - cent[b])
                           for i, a in enumerate(ks) for b in ks[i + 1:]])
        print("\n  组内位置波动 %.4f | 组间位置间距 %.4f | 比值 %.2f"
              % (within, between, between / max(within, 1e-9)))
        print("  -> 比值大 = 位置几乎可以区分人 (模型认人就是在认位置)")

    # ---------- Q1: 躯干倾角能否区分状态 ----------
    print("\n" + "=" * 84)
    print("Q1. 躯干倾角 (0=躺平, 90=直立) 的可分性")
    print("=" * 84)
    by_act = collections.defaultdict(list)
    for r in recs:
        a = torso_angle(r['original_kps'])
        ok = r['label_mask'].all(axis=1)
        for i in range(len(a)):
            if ok[i]:
                by_act[r['action']].append(float(a[i]))
    print("%-22s %6s %10s %10s %10s" % ("动作", "帧数", "中位角", "P10", "P90"))
    print("-" * 64)
    for act in sorted(by_act):
        v = np.asarray(by_act[act])
        print("%-22s %6d %10.1f %10.1f %10.1f"
              % (ACTION_CN.get(act, act), len(v), np.median(v),
                 np.percentile(v, 10), np.percentile(v, 90)))

    # 二分类: 躺下 vs 其余
    lie = np.asarray(by_act.get('lie', []))
    others = np.concatenate([np.asarray(v) for k, v in by_act.items() if k != 'lie'])
    print("\n  躺下 vs 其余:")
    print("    躺下   中位 %.1f 度, IQR [%.1f, %.1f], n=%d"
          % (np.median(lie), np.percentile(lie, 25), np.percentile(lie, 75), len(lie)))
    print("    其余   中位 %.1f 度, IQR [%.1f, %.1f], n=%d"
          % (np.median(others), np.percentile(others, 25),
             np.percentile(others, 75), len(others)))
    thr = 60.0
    tp = (lie < thr).sum(); fn = len(lie) - tp
    fp = (others < thr).sum(); tn = len(others) - fp
    print("    用固定阈值 %.0f 度: 躺下召回 %.3f, 其余误判率 %.3f"
          % (thr, tp / max(len(lie), 1), fp / max(len(others), 1)))

    # ---------- Q2: CSI 能否预测躯干倾角 / 绝对位置 ----------
    print("\n" + "=" * 84)
    print("Q2. 从 CSI 预测 (RF, 方案B: train=受试者1+2, test=受试者3)")
    print("=" * 84)

    def win_feats(r, s, e):
        seg = r['X'][s:e + 1]
        mu = seg.mean(axis=0, keepdims=True)
        sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
        sn = (seg - mu) / sd
        return np.concatenate([sn.mean(axis=0), sn.std(axis=0),
                               np.abs(np.diff(sn, axis=0)).mean(axis=0)
                               if len(sn) > 1 else np.zeros(seg.shape[1])])

    def build(recs_, window_sec=2.0, stride_sec=0.25):
        F, ANG, PX, PY, ACT, SUBJ = [], [], [], [], [], []
        for r in recs_:
            ts = r['ts']
            fps = (len(ts) - 1) / float(ts[-1] - ts[0])
            w = max(4, int(round(window_sec * fps)))
            st = max(1, int(round(stride_sec * fps)))
            for s in range(0, len(ts) - w + 1, st):
                e = s + w - 1
                if np.diff(ts[s:e + 1]).max() > 0.5:
                    continue
                if not r['label_mask'][e].all():
                    continue
                F.append(win_feats(r, s, e))
                ANG.append(float(torso_angle(r['original_kps'][e:e + 1])[0]))
                PX.append(float(r['original_kps'][e, 8, 0]))
                PY.append(float(r['original_kps'][e, 8, 1]))
                ACT.append(r['action'])
                SUBJ.append(r['subject'])
        return (np.asarray(F, np.float32), np.asarray(ANG), np.asarray(PX),
                np.asarray(PY), np.asarray(ACT), np.asarray(SUBJ))

    tr_recs, va_recs, te_recs = split_scheme_b(recs)
    Xtr, Atr, PXtr, PYtr, ACtr, STr = build(tr_recs)
    Xte, Ate, PXte, PYte, ACte, STe = build(te_recs)
    print("训练窗 %d | 测试窗 %d" % (len(Xtr), len(Xte)))
    sc = StandardScaler().fit(Xtr)

    # (a) 回归躯干倾角
    reg = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    reg.fit(sc.transform(Xtr), Atr)
    pa = reg.predict(sc.transform(Xte))
    r_corr = float(np.corrcoef(pa, Ate)[0, 1])
    base_ang = float(np.mean(Atr))
    print("\n  (a) 躯干倾角回归:")
    print("      预测 vs 真值 相关系数 r = %+.4f" % r_corr)
    print("      误差: MAE %.2f 度 | 常数基线(训练均值) MAE %.2f 度"
          % (np.abs(pa - Ate).mean(), np.abs(Ate - base_ang).mean()))
    for tol in (15, 30, 45):
        print("      |误差|<=%d 度 的比例: 模型 %.3f | 常数基线 %.3f"
              % (tol, (np.abs(pa - Ate) <= tol).mean(),
                 (np.abs(Ate - base_ang) <= tol).mean()))

    # (b) 二分类: 躺下 vs 其余 (用躯干角 < 60 度 作为标签)
    def is_lie(ang, act):
        return (ang < 60.0) & (act == 'lie')
    ytr = np.array([1 if (a < 60 and act == 'lie') else 0
                    for a, act in zip(Atr, ACtr)])
    yte = np.array([1 if (a < 60 and act == 'lie') else 0
                    for a, act in zip(Ate, ACte)])
    print("\n  (b) 离散状态二分类 (躺下 vs 其余):")
    print("      训练集正样本 %d/%d | 测试集正样本 %d/%d"
          % (ytr.sum(), len(ytr), yte.sum(), len(yte)))
    if ytr.sum() > 10 and yte.sum() > 0:
        clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                     random_state=42, n_jobs=-1)
        clf.fit(sc.transform(Xtr), ytr)
        pp = clf.predict(sc.transform(Xte))
        def prf(y, p):
            tp = int(((p == 1) & (y == 1)).sum())
            fp = int(((p == 1) & (y == 0)).sum())
            fn = int(((p == 0) & (y == 1)).sum())
            tn = int(((p == 0) & (y == 0)).sum())
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            acc = (tp + tn) / max(len(y), 1)
            return tp, fp, fn, tn, prec, rec, f1, acc
        tp, fp, fn, tn, prec, rec, f1, acc = prf(yte, pp)
        print("      模型: TP %d FP %d FN %d TN %d | 精确 %.3f 召回 %.3f F1 %.3f 准确 %.3f"
              % (tp, fp, fn, tn, prec, rec, f1, acc))
        # 反事实: 静态
        pconst = np.full(len(yte), 1 if ytr.mean() > .5 else 0)
        tp2, fp2, fn2, tn2, pr2, rc2, f12, ac2 = prf(yte, pconst)
        print("      常数基线: 精确 %.3f 召回 %.3f F1 %.3f 准确 %.3f" % (pr2, rc2, f12, ac2))
        print("      -> 增益 ΔF1 %+.3f | Δ准确 %+.3f"
              % (f1 - f12, acc - ac2))
        # 逐动作: 躺下类召回
        lie_mask = ACte == 'lie'
        if lie_mask.any():
            print("      躺下类召回 %.3f (n=%d) | 其余类误报率 %.3f"
                  % ((pp[lie_mask] == 1).mean(), lie_mask.sum(),
                     (pp[~lie_mask] == 1).mean()))

    # (c) 回归绝对位置 (老师建议的"空间自由度")
    print("\n  (c) 绝对位置回归 (Pelvis 的 x/y, 归一化坐标):")
    for name, ptr, pte in (("x", PXtr, PXte), ("y", PYtr, PYte)):
        rg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rg.fit(sc.transform(Xtr), ptr)
        pp2 = rg.predict(sc.transform(Xte))
        base = float(np.mean(ptr))
        print("      %s: r = %+.4f | MAE %.4f | 常数基线 MAE %.4f | 增益 %+.1f%%"
              % (name, float(np.corrcoef(pp2, pte)[0, 1]),
                 np.abs(pp2 - pte).mean(), np.abs(pte - base).mean(),
                 100 * (1 - np.abs(pp2 - pte).mean() /
                        max(np.abs(pte - base).mean(), 1e-9))))

    # 位置能否区分动作 (若能, 说明位置是混杂因素)
    print("\n  (d) 位置本身能否当动作分类器 (只用位置预测动作):")
    pos_clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    pos_tr = np.stack([PXtr, PYtr], 1)
    pos_te = np.stack([PXte, PYte], 1)
    pos_clf.fit(pos_tr, ACtr)
    print("      只用 (x,y) 预测动作: test 准确率 %.4f (多数类 %.4f)"
          % (pos_clf.score(pos_te, ACte),
             max(collections.Counter(ACtr).values()) / len(ACtr)))


if __name__ == "__main__":
    main()
