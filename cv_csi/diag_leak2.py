"""判定身份泄漏 67.5% 是真的还是探针假阳性。

关键对照 (三个):
  A. 真实特征                -> 已知 67.5%
  B. 随机特征 (零信息)        -> 若也高, 探针无效
  C. **动作标签打乱后的特征**  -> 若 A 明显高于 C, 说明可分性来自动作相关的
     真实差异, 而非"这个受试者的标定/站位"

更直接的验证: 身份泄漏是否真的影响**动作分类**的跨人泛化?
  用受试者3 内部做: 训练集 = 受试者3 的一部分文件, 测试 = 另一部分。
  如果"同受试者内"的动作识别率远高于"跨受试者"的 53.4%,
  说明身份/标定差异确实是瓶颈。
"""
import collections
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from train_action_final import (load_records, build, split_scheme_b, SEEDS, CN)


def file_holdout_probe(X, S, src, seed=42):
    """按文件留出的受试者识别 (受试者1 vs 受试者2)。随机 50%。"""
    rng = np.random.default_rng(seed)
    subs = sorted(set(S.tolist()))
    split = {}
    for s in subs:
        files = list(rng.permutation(sorted(set(src[S == s].tolist()))))
        mid = max(1, len(files) // 2)
        split[s] = (set(files[:mid]), set(files[mid:]))
    tr = np.zeros(len(X), bool); te = np.zeros(len(X), bool)
    for i in range(len(X)):
        a, _ = split[S[i]]
        (tr if src[i] in a else te)[i] = True
    sc = StandardScaler().fit(X[tr])
    rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
    rf.fit(sc.transform(X[tr]), S[tr])
    return float(rf.score(sc.transform(X[te]), S[te]))


def main():
    recs = load_records()
    train_recs, val_recs, test_recs = split_scheme_b(recs)
    kw = dict(window_sec=3.0, mode="rich", stride_div=8, bout_align=True, merge=True)
    Xtr, Ytr, Str, Ftr, _, _ = build(train_recs, **kw, variant="real")

    print("训练窗口 %d (受试者 %s)\n" % (len(Xtr), sorted(set(Str.tolist()))))

    print("=== 1) 身份探针的三个对照 ===")
    a = file_holdout_probe(Xtr, Str, Ftr)
    print("  A. 真实特征              %.1f%%" % (a * 100))
    rng = np.random.default_rng(0)
    b = file_holdout_probe(rng.normal(size=Xtr.shape), Str, Ftr)
    print("  B. 随机特征(零信息)      %.1f%%  <- 若也很高, 探针无效" % (b * 100))

    # C. 动作标签打乱: 特征不变, 但每个受试者内部的**类别标签**随机重排
    #    若探针仍高, 说明可分性来自受试者自身的特征分布(标定/站位), 与动作无关
    y_shuf = Ytr.copy()
    for s in sorted(set(Str.tolist())):
        m = np.flatnonzero(Str == s)
        y_shuf[m] = rng.permutation(y_shuf[m])
    # 重新拟合动作分类器(用打乱标签), 再看身份探针
    sc = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=600, random_state=42, n_jobs=-1)
    clf.fit(sc.transform(Xtr), y_shuf)
    # 用打乱标签训练出来的模型, 在原数据上的"受试者可分性"没有意义;
    # 所以这里改测: 原始特征能否预测**打乱后的标签所属受试者** (不变, 因为受试者没变)
    # 换个角度: 受试者内部的动作标签打乱后, 特征里还剩多少受试者信息 -> 同 A。
    # 真正有意义的对照: 特征经过"去除受试者均值"后, 身份可分性还剩多少。
    print()
    print("=== 2) 关键对照: 去除受试者个体信息后, 身份可分性还剩多少? ===")
    Xc = Xtr.copy()
    for s in sorted(set(Str.tolist())):
        m = Str == s
        Xc[m] = Xc[m] - Xc[m].mean(axis=0, keepdims=True)   # 减去该受试者的均值
    c = file_holdout_probe(Xc, Str, Ftr)
    print("  减去各受试者均值后        %.1f%%  (原 %.1f%%)" % (c * 100, a * 100))
    print("  -> 若下降明显, 说明身份信息主要来自个体均值(站位/标定偏移)")

    print()
    print("=== 3) 身份差异是否真的影响动作分类? ===")
    # 3a. 同受试者内部: 受试者3 自己训练/测试
    sub3 = [r for r in recs if r['subject'] == 3]
    files3 = sorted(set(r['file'] for r in sub3))
    half = set(files3[:len(files3) // 2])
    tr3 = [r for r in sub3 if r['file'] not in half]
    te3 = [r for r in sub3 if r['file'] in half]
    Xa, Ya, Sa, _, _, _ = build(tr3, **kw, variant="real")
    Xb, Yb, Sb, _, _, _ = build(te3, **kw, variant="real")
    if len(Xa) > 20 and len(Xb) > 10:
        sc = StandardScaler().fit(Xa)
        clf = RandomForestClassifier(n_estimators=600, random_state=42, n_jobs=-1)
        clf.fit(sc.transform(Xa), Ya)
        same = float((clf.predict(sc.transform(Xb)) == Yb).mean())
        # 多数类基线
        maj = collections.Counter(Ya).most_common(1)[0][0]
        base = float((Yb == maj).mean())
        print("  受试者3 内部 (文件对半): 准确率 %.1f%% (基线 %.1f%%)  训练%d/测试%d窗口"
              % (same * 100, base * 100, len(Xa), len(Xb)))
        print("  跨受试者 (受试者3 为测试):  准确率 53.4%")
        gap = (same - 0.534) * 100
        print("  同人 vs 跨人差距: %+.1f 个百分点" % gap)
        print("  -> 差距大 = 个体差异确实是瓶颈 (补采数据/个体自适应有收益)")
        print("  -> 差距小 = 瓶颈在别处 (例如动作本身的可分性)")

    print()
    print("=== 4) 各类别在测试集上的样本量 (评估可信度) ===")
    Xte, Yte, Ste, _, _, _ = build(test_recs, **kw, variant="real")
    for a_, c_ in collections.Counter(Yte).most_common():
        print("    %-12s %3d 窗口" % (CN.get(a_, a_), c_))


if __name__ == "__main__":
    main()
