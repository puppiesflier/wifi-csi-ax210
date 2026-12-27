"""核心诊断: 为什么 amp 跨人泛化好, diff 差? 以及能不能修好 diff。

线索 (diag_ax210_amp_vs_diff.py):
    方差分解 (单人 train):
        amp   动作|人 73.7%   其余 26.3%
        diff  动作|人  7.0%   其余 93.0%    <- 93% 是同动作内的细碎抖动
    动作内时序自相关:  amp 0.874   diff 0.773  (diff 的抖动也是有结构的)

假设 H:
    **diff 的方差几乎全在"同动作内的细碎抖动"上, 而这部分是"人级"的**
    —— 每个人抖动的模式不同 (体型、动作习惯、接收位置)。
    跨人时这部分对不上, 所以模型学到的"diff → 姿态"映射失效。
    而 amp 的方差集中在"动作级差异"上, 这部分**与人无关**, 所以能泛化。

    验证: 用双人 (受试1+2) 数据做方差分解, 看人级方差占比。
        若 diff 的人级方差占比 >> amp, 则 H 成立。

可操作的修法 (如果 H 成立):
    **对 diff 做时间平滑**, 把细碎抖动滤掉, 只保留动作级的低频动态。
    具体: diff 特征再做一次滑动平均 (窗口 3~9 帧 = 0.15~0.45s)。
    看平滑后的:
        - 动作|人 方差占比是否上升 (噪声被滤掉了)
        - 动作/静止 可分性是否上升
    这不需要重训, 纯特征层就能验证。

用法: python diag_ax210_diff_smooth.py
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def auc(score, lab):
    pos, neg = score[lab], score[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(cnt / (len(pos) * len(neg)))


def make_smooth(csi, win):
    """对 diff 特征做滑动平均 (win 帧)。"""
    d = np.diff(csi, axis=0, prepend=csi[:1])
    if win <= 1:
        return d.astype('float32')
    k = np.ones(win) / win
    # 沿时间轴做卷积 (逐列)
    out = np.empty_like(d)
    for c in range(d.shape[1]):
        out[:, c] = np.convolve(d[:, c], k, mode='same')
    return out.astype('float32')


def variance_split(X, subj, act):
    """把 X 的方差拆成 人级 / 动作|人 / 同动作内。

    逐行减去所属组(人 / 人+动作)的均值, 差值的方差就是该层的贡献。
    """
    total = X.var(0).sum()
    if total <= 0:
        return 0.0, 0.0
    subs = np.unique(subj)
    means = np.stack([X[subj == s].mean(0) for s in subs])
    idx = np.searchsorted(subs, subj)
    pm = X - means[idx]
    v_person = total - pm.var(0).sum()
    rm = pm.copy()
    for s in subs:
        for a in np.unique(act[subj == s]):
            sel = (subj == s) & (act == a)
            rm[sel] = rm[sel] - rm[sel].mean(0)
    v_action = pm.var(0).sum() - rm.var(0).sum()
    return v_person / total, v_action / total


def window_labels(recs, stride=5):
    """按 SeqDataset 的口径生成逐窗口标签 (动作/静止 / 受试者 / 文件)。"""
    la, ls, lf = [], [], []
    for r in recs:
        for s in range(0, len(r['ts']) - 20 + 1, stride):
            e = s + 19
            if not r['label_mask'][e].any():
                continue
            la.append(r['action'] != 'stand')
            ls.append(r['subject'])
            lf.append(r['file'])
    return np.array(la), np.array(ls), np.array(lf)


def act_labels(recs, stride=5):
    """逐窗口的动作标签 (用于方差分解里按 (受试者, 动作) 分组)。"""
    la = []
    for r in recs:
        for s in range(0, len(r['ts']) - 20 + 1, stride):
            e = s + 19
            if not r['label_mask'][e].any():
                continue
            la.append(r['action'])
    return np.array(la)


def main():
    records = T.load_records(T.DATA)
    tr2 = [r for r in records if r['subject'] in (1, 2)]
    tr_cross, _, te = T.split_cross_subject(records)

    print("=" * 100)
    print("A. 方差分解 (双人 train = 受试者1+2) —— 人级方差占比")
    print("=" * 100)
    print("  %-24s %12s %12s %12s"
          % ('特征', '人级%', '动作|人%', '同动作内%'))
    print("  " + "-" * 64)
    for feat in ('amp', 'diff', 'ampdiff'):
        prep = T.fit_preprocessing(tr2, feat=feat, norm='perlink')
        ds = T.SeqDataset(tr2, prep, dual=False); ds.attach(prep)
        X = T.window_features(ds, prep)
        # window_features 与 ds.samples 必须同长, 否则按 window_labels 重算
        _, subj, _ = window_labels(tr2)
        act = act_labels(tr2)
        if len(X) != len(subj):
            print("  %-24s 窗口数不一致 (%d vs %d), 跳过"
                  % (feat, len(X), len(subj)))
            continue
        vp, va = variance_split(X, subj, act)
        print("  %-24s %11.1f%% %11.1f%% %11.1f%%"
              % (feat, vp * 100, va * 100, (1 - vp - va) * 100))

    print()
    print("=" * 100)
    print("B. 对 diff 做时间平滑 —— 噪声能否被滤掉?")
    print("=" * 100)
    print("  (win = 平滑窗口帧数, 20fps 下 win=5 -> 0.25s)")
    print()
    print("  %-6s %12s %12s %14s"
          % ('win', '人级%', '动作|人%', '跨人动作AUC'))
    print("  " + "-" * 52)
    for win in (1, 3, 5, 9, 15, 25):
        # 逐窗口取特征 (均值+标准差), 与 window_features 同口径
        def win_feats(recs):
            out = []
            for r in recs:
                fx = make_smooth(r['csi'], win)
                for s in range(0, len(r['ts']) - 20 + 1, 5):
                    e = s + 19
                    if not r['label_mask'][e].any():
                        continue
                    seg = fx[s:e + 1]
                    out.append(np.concatenate([seg.mean(0), seg.std(0)]))
            return np.array(out)

        Xtr = win_feats(tr2)
        Xte = win_feats(te)
        ytr, str_, src_tr = window_labels(tr2)
        yte, ste, src_te = window_labels(te)
        # 人级/动作级方差 (用受试1+2 的逐窗口标签)
        vp, va = variance_split(Xtr, str_, act_labels(tr2))
        # 跨人判别: 训练=受试者1+2, 测试=受试者3
        Xall = np.vstack([Xtr, Xte])
        yall = np.concatenate([ytr, yte])
        sall = np.concatenate([str_, ste])

        # 动作/静止 可分性 (train 内部 + test)
        def sep_auc(X, y, groups):
            """**跨人**的动作/静止 AUROC: 训练集全部, 测试集留出的受试者。

            注意: 标签是**文件级**的 (一个动作文件里的窗口全是同一类),
            所以按文件留一会导致测试集只有一类 -> 算不了 AUROC。
            必须按**受试者**留出: 训练用受试者1+2, 测试用受试者3。
            """
            subs = np.unique(groups)
            accs = []
            for s in subs:
                tef = (groups == s)
                trf = ~tef
                if len(set(y[trf].tolist())) < 2 or len(set(y[tef].tolist())) < 2:
                    continue
                mu = X[trf].mean(0)
                sd = np.maximum(X[trf].std(0), 1e-6)
                A = np.c_[(X[trf] - mu) / sd, np.ones(trf.sum())]
                w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]),
                                    A.T @ y[trf].astype(float))
                B = np.c_[(X[tef] - mu) / sd, np.ones(tef.sum())]
                a = auc(B @ w, y[tef])
                if a == a:
                    accs.append(a)
            return np.mean(accs) if accs else float('nan')

        a_tr = sep_auc(Xall, yall, sall)
        print("  %-6d %11.1f%% %11.1f%% %14s %14.3f"
              % (win, vp * 100, va * 100, '-', a_tr))


if __name__ == '__main__':
    main()
