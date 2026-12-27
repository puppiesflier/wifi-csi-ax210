"""为什么 amp 跨人泛化好, diff 差?

已知 (cross 划分, train=受试1, val=受试2, test=受试3):
    x_amp               E3=0.3866  倍数 4.04x  可分 0.408  动态比 1.776
    x_ampdiff_adapter   E3=0.3632  倍数 3.80x  可分 0.358  动态比 1.640
    x_native_ampdiff    E3=0.2096  倍数 2.19x  可分 0.270  动态比 1.876
    (diff 系在 legacy 下 E3 只有 0.17~0.19)

假设:
    H1 **差分放大了个体差异**: diff = 幅度的一阶时间差分, 幅度里的
       "这个人/这个房间的静态结构" 在差分后残留得更多 (差分只去掉常数项,
       去掉的是"缓慢漂移", 保留的是"高频抖动")。跨人时这部分是噪声。
    H2 **幅度的静态多径结构反而是有效的个体特征**: 模型用它来定位
       "这个人在这个房间的位置", 而这个位置与姿态强相关 (canonical 化
       之后位置信息被去掉, 但幅度里的空间模式还在)。
    H3 **差分需要更长的时间基线才稳定**: 20fps 下 diff 的窗口噪声大。

检验方法 (不需要重训, 直接在**特征空间**上做):
    A. 训练一个"识别受试者"的线性分类器, 分别在 amp / diff 特征上。
       若 diff 特征的"识人"能力 >> amp, 说明 diff 保留了更多个体信息 (H1)
    B. 算每个特征在**受试者之间**的方差占比 vs **动作之间**的方差占比。
       若 diff 的人间方差占比高 => diff 主要在编码"是谁" (H1/H2)
    C. 受试者3 的 diff 特征分布 与 训练集(受试1) 有多接近? (跨人迁移的难度)
    D. **差分的时域平滑**: 对 diff 特征再做一次时间差分(等价二阶差分),
       看跨人判别 AUC 是否变化。

另外要检验: 训练集里**受试者2 的 amp 特征**是不是更接近受试者3?
(如果受试者3 与受试者2 的"房间/位置"更像, 就解释为什么 amp 泛化好)
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def auc(score, lab):
    pos, neg = score[lab], score[~lab]
    cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(cnt / (len(pos) * len(neg)))


def window_feats(ds, prep, feat, norm):
    """自己算窗口级特征 (逐维均值+标准差)。"""
    out = []
    for ri, start, end in ds.samples:
        r = ds.records[ri]
        x = T.make_feature(r['csi'], feat, norm)[start:end + 1]
        out.append(np.concatenate([x.mean(0), x.std(0)]))
    return np.array(out)


def main():
    records = T.load_records(T.DATA)
    tr, va, te = T.split_cross_subject(records)   # train=受试1, val=受试2, test=受试3

    print("=" * 96)
    print("A. 特征空间的「识人」能力 (线性判别, 留一文件)")
    print("=" * 96)
    print("  用受试者1+受试者2 训练集(两个人), 看特征能不能分出是谁")
    print("  若某特征的'识人'能力 >> 0.5, 说明它主要在编码个体身份")
    print()
    tr2 = [r for r in records if r['subject'] in (1, 2)]
    for feat, norm in (('amp', 'perlink'), ('diff', 'perlink'),
                       ('ampdiff', 'perlink')):
        prep = T.fit_preprocessing(tr2, feat=feat, norm=norm)
        ds_tr = T.SeqDataset(tr2, prep, dual=False)
        ds_tr.attach(prep)
        Xtr = window_feats(ds_tr, prep, feat, norm)
        ytr = np.array([ds_tr.records[ri]['subject'] for ri, _, _ in ds_tr.samples])
        src = np.array([ds_tr.records[ri]['file'] for ri, _, _ in ds_tr.samples])
        accs = []
        for f in sorted(set(src.tolist())):
            te_f = (src == f)
            tr_f = ~te_f
            if len(set(ytr[tr_f].tolist())) < 2:
                continue
            mu = Xtr[tr_f].mean(0)
            sd = np.maximum(Xtr[tr_f].std(0), 1e-6)
            A = np.c_[(Xtr[tr_f] - mu) / sd, np.ones(tr_f.sum())]
            w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ ytr[tr_f])
            B = np.c_[(Xtr[te_f] - mu) / sd, np.ones(te_f.sum())]
            accs.append(float(np.mean((B @ w > 0.5) == (ytr[te_f] > 0.5))))
        print("  %-10s 识人准确率(留一文件) %.3f  (n=%d 文件)"
              % (feat, np.mean(accs) if accs else float('nan'), len(accs)))

    print()
    print("=" * 96)
    print("B. 方差分解: 特征里有多少是「谁」, 多少是「做什么」")
    print("=" * 96)
    for feat, norm in (('amp', 'perlink'), ('diff', 'perlink'),
                       ('ampdiff', 'perlink')):
        prep = T.fit_preprocessing(tr, feat=feat, norm=norm)
        ds = T.SeqDataset(tr, prep, dual=False)
        ds.attach(prep)
        X = window_feats(ds, prep, feat, norm)
        subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        total = X.var(0).sum()
        pm = X - np.stack([X[subj == s].mean(0) for s in np.unique(subj)])
        v_person = total - pm.var(0).sum()
        rm = pm.copy()
        for s in np.unique(subj):
            for a in np.unique(act[subj == s]):
                sel = (subj == s) & (act == a)
                rm[sel] = rm[sel] - rm[sel].mean(0)
        v_action = pm.var(0).sum() - rm.var(0).sum()
        print("  %-10s 人级 %5.1f%%   动作|人 %5.1f%%   其余 %5.1f%%"
              % (feat, v_person / total * 100, v_action / total * 100,
                 (total - v_person - v_action) / total * 100))

    print()
    print("=" * 96)
    print("C. 跨人迁移难度: 受试者3 的特征离训练集(受试者1) 有多远")
    print("=" * 96)
    print("  (用特征空间的标准化余弦距离; 越小 = 越像训练集的人)")
    for feat, norm in (('amp', 'perlink'), ('diff', 'perlink')):
        prep = T.fit_preprocessing(tr, feat=feat, norm=norm)
        ds_tr = T.SeqDataset(tr, prep, dual=False); ds_tr.attach(prep)
        ds_te = T.SeqDataset(te, prep, dual=False); ds_te.attach(prep)
        Xtr = window_feats(ds_tr, prep, feat, norm)
        Xte = window_feats(ds_te, prep, feat, norm)
        mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
        A = (Xtr - mu) / sd
        B = (Xte - mu) / sd
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
        B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
        # 受试者3 与训练集全体的最小余弦距离
        sim = B @ A.T
        print("  %-10s 受试者3 到训练集的最小余弦距离 中位数 %.3f "
              "(越大=越不相似)"
              % (feat, np.median(sim.max(1))))

    print()
    print("=" * 96)
    print("D. 差分的二阶差分 (更强的动态) 会不会改善跨人判别?")
    print("=" * 96)
    for feat, norm in (('diff', 'perlink'), ('ampdiff', 'perlink')):
        prep = T.fit_preprocessing(tr, feat=feat, norm=norm)
        ds_tr = T.SeqDataset(tr, prep, dual=False); ds_tr.attach(prep)
        ds_te = T.SeqDataset(te, prep, dual=False); ds_te.attach(prep)
        # 判别目标: 受试者1 的动作帧 vs 受试者3 的动作帧 (跨人动作可分性)
        for tag, dset, idx in (('受试者1(train)', ds_tr, None),
                                ('受试者3(test)', ds_te, None)):
            X = window_feats(dset, prep, feat, norm)
            subj = np.array([dset.records[ri]['subject'] for ri, _, _ in dset.samples])
            act = np.array([dset.records[ri]['action'] for ri, _, _ in dset.samples])
            src = np.array([dset.records[ri]['file'] for ri, _, _ in dset.samples])
            y = np.array([act[i] != 'stand' for i in range(len(X))], int)
            accs = []
            for f in sorted(set(src.tolist())):
                tef = (src == f)
                trf = ~tef
                if len(set(y[trf].tolist())) < 2:
                    continue
                mu = X[trf].mean(0)
                sd = np.maximum(X[trf].std(0), 1e-6)
                A = np.c_[(X[trf] - mu) / sd, np.ones(trf.sum())]
                w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ y[trf])
                B = np.c_[(X[tef] - mu) / sd, np.ones(tef.sum())]
                s = B @ w
                accs.append(auc(s, y[tef]))
            print("  %-10s %-16s 动作/静止 可分性 AUC %.3f"
                  % (feat, tag, np.mean(accs) if accs else float('nan')))

    print()
    print("=" * 96)
    print("E. 关键: 动作内残余方差是「噪声」还是「结构」?")
    print("=" * 96)
    print("  做法: 取同一动作内的窗口特征序列, 算它的**时序自相关**。")
    print("        自相关 ≈ 0  => 纯噪声 (diff 特征应该是这样)")
    print("        自相关 > 0  => 有结构 (amp 特征应该是这样)")
    print("        跨人时, 只有有结构的差异才能泛化。")
    for feat, norm in (('amp', 'perlink'), ('diff', 'perlink'),
                       ('ampdiff', 'perlink')):
        prep = T.fit_preprocessing(tr, feat=feat, norm=norm)
        ds = T.SeqDataset(tr, prep, dual=False); ds.attach(prep)
        X = window_feats(ds, prep, feat, norm)
        act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
        acs = []
        for f in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == f)
            if len(idx) < 8:
                continue
            for a in set(act[idx].tolist()):
                sel = idx[act[idx] == a]
                if len(sel) < 8:
                    continue
                Z = X[sel] - X[sel].mean(0)
                Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
                acs.append(float((Z[1:] * Z[:-1]).sum(1).mean()))
        print("  %-10s 动作内时序自相关 %.3f  (n=%d 段)"
              % (feat, np.mean(acs) if acs else float('nan'), len(acs)))


if __name__ == '__main__':
    main()
