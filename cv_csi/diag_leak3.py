"""重做身份泄漏判定 —— 用正确的对照设计。

前两版探针都无效, 已实测证伪:
  v1: 在训练集上评估 -> RF 不欠拟合, 随机特征也 100%
  v2: 按文件留出 -> 随机特征也 65% (特征维度高, RF 照样拟合噪声)

根本原因: 1152 维特征、341 个样本, RF 能把任何随机标签拟合到接近完美,
所以"能区分"不构成"包含该信息"的证据。

**正确做法**: 看**实际任务**上身份差异是否造成损害, 而不是看特征能不能
区分身份。三个层次的对照:
  1. 跨受试者 (受试者3 测试)          -> 已知 53.4%
  2. 受试者3 内部, **同一动作**的文件对半分 -> 同人同动作, 只差采集批次
  3. 随机标签对照: 训练集标签打乱后跨受试者准确率 -> 若也高, 说明是泄漏
"""
import collections
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from train_action_final import load_records, build, split_scheme_b, CN

KW = dict(window_sec=3.0, mode="rich", stride_div=8, bout_align=True, merge=True)


def fit_eval(Xtr, Ytr, Xte, Yte):
    sc = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=600, random_state=42, n_jobs=-1)
    clf.fit(sc.transform(Xtr), Ytr)
    pred = clf.predict(sc.transform(Xte))
    acc = float((pred == Yte).mean())
    maj = collections.Counter(Ytr).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    return acc, base, pred


def main():
    recs = load_records()
    train_recs, val_recs, test_recs = split_scheme_b(recs)

    print("=== 1) 随机标签对照 (最关键: 若跨受试者也高, 就是泄漏) ===")
    Xtr, Ytr, Str, Ftr, _, _ = build(train_recs, **KW, variant="real")
    Xte, Yte, Ste, Fte, _, _ = build(test_recs, **KW, variant="real")
    acc_real, base, _ = fit_eval(Xtr, Ytr, Xte, Yte)
    print("  真实标签: 跨受试者准确率 %.1f%% (基线 %.1f%%)" % (acc_real * 100, base * 100))

    rng = np.random.default_rng(0)
    accs = []
    for sd in range(5):
        y_shuf = Ytr.copy()
        for s in sorted(set(Str.tolist())):
            m = np.flatnonzero(Str == s)
            y_shuf[m] = rng.permutation(y_shuf[m])
        a, _, _ = fit_eval(Xtr, y_shuf, Xte, Yte)
        accs.append(a)
    print("  标签打乱 (5次): 跨受试者准确率 %s | 均值 %.1f%%"
          % (" ".join("%.1f%%" % (a * 100) for a in accs), np.mean(accs) * 100))
    print("  -> 若打乱后仍明显高于基线, 说明存在泄漏")

    print()
    print("=== 2) 同受试者内部, 只按同一动作的文件对半分 ===")
    sub3 = [r for r in recs if r['subject'] == 3]
    by_act = collections.defaultdict(list)
    for r in sub3:
        by_act[r['action']].append(r)
    for act, rs in sorted(by_act.items()):
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda r: r['file'])
        half = len(rs) // 2
        A = rs[:half]; B = rs[half:]
        Xa, Ya, _, _, _, _ = build(A, **KW, variant="real")
        Xb, Yb, _, _, _, _ = build(B, **KW, variant="real")
        if len(Xa) < 8 or len(Xb) < 4:
            continue
        # 只保留该动作的窗口 (build 已按文件聚合, 标签自然都是该动作或合并后的)
        acc, _, _ = fit_eval(Xa, Ya, Xb, Yb)
        print("  %-10s 文件%d/%d  同动作同人: 准确率 %.1f%% (窗口 %d->%d)"
              % (CN.get(act, act), len(A), len(B), acc * 100, len(Xa), len(Xb)))

    print()
    print("=== 3) 受试者3 全部动作: 文件对半 (需保证两半动作分布可比) ===")
    files3 = sorted(set(r['file'] for r in sub3))
    # 按动作交替分半, 保证两半的动作分布接近
    by_act_files = collections.defaultdict(list)
    for r in sub3:
        by_act_files[r['action']].append(r['file'])
    halfA, halfB = set(), set()
    for act, fs in by_act_files.items():
        for i, f in enumerate(sorted(fs)):
            (halfA if i % 2 == 0 else halfB).add(f)
    A = [r for r in sub3 if r['file'] in halfA]
    B = [r for r in sub3 if r['file'] in halfB]
    Xa, Ya, _, _, _, _ = build(A, **KW, variant="real")
    Xb, Yb, _, _, _, _ = build(B, **KW, variant="real")
    acc, base, _ = fit_eval(Xa, Ya, Xb, Yb)
    print("  受试者3 内部 (动作均衡分半): 准确率 %.1f%% (基线 %.1f%%) 窗口 %d->%d"
          % (acc * 100, base * 100, len(Xa), len(Xb)))
    print("  跨受试者 (受试者3 测试):      准确率 %.1f%%" % (acc_real * 100))
    print("  -> 同人 %.1f%% vs 跨人 %.1f%%, 差 %+.1f 个百分点"
          % (acc * 100, acc_real * 100, (acc - acc_real) * 100))

    print()
    print("=== 4) 每个受试者内部的类别分布 (受试者3 缺哪些) ===")
    for s in (1, 2, 3):
        acts = collections.Counter(r['action'] for r in recs if r['subject'] == s)
        print("  受试者%d: %s" % (s, dict(acts)))


if __name__ == "__main__":
    main()
