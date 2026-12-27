"""根因定位: 跨被试为什么掉到随机水平?

上一版诊断结论:
    A 被试内按 bout 划分  46.6%  (随机 7.7%)  -> CSI 含动作信息
    B 被试内段级随机      63.6%  -> 含泄漏
    C 跨被试 LOSO          4.2%  (随机 7.7%)  -> 完全失效

三种可能:
    H1 每个被试的 CSI 有固定的"个体偏移"(站位/体型/朝向), 淹没了动作差异
    H2 特征维度太高 (720), 样本太少 (216), 模型学不动
    H3 动作之间本来就不可分, A 靠的是泄漏

逐个验证。
"""
import numpy as np, glob, os, re, collections
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut


def canon(fn):
    s = re.sub(r'^\d+', '', os.path.splitext(fn)[0])
    for k, v in [('前后走', '前后走'), ('左右走', '左右走'), ('前后', '前后走'), ('左右', '左右走'),
                 ('右前抬', '右前抬'), ('左前抬', '左前抬'), ('右侧抬', '右侧抬'), ('左侧抬', '左侧抬'),
                 ('抬双手', '双手举'), ('双手举', '双手举'), ('弯腰', '弯腰'), ('转身', '转身'),
                 ('坐站', '坐站'), ('蹲站', '蹲站'), ('躺下', '躺下'), ('静止', '静止')]:
        if k in s:
            return v
    return s


def bouts(c):
    if c in ('前后走', '左右走', '躺下'):
        return [25.0, 15.0]
    return [25.0, 15.0, 5.0]


def build():
    X, Y, S, Bout = [], [], [], []
    for p in sorted(glob.glob(r'D:\WiFi-CSI\usb_camera\*.npz')):
        d = np.load(p, allow_pickle=True)
        if 'kps' not in d:
            continue
        csi, ts = d['csi'], d['ts']
        t = ts - ts[0]
        c = canon(os.path.basename(p))
        for bi, st in enumerate(bouts(c)):
            s = st
            while s + 5.0 <= t[-1] - 1.0:
                m = (t >= s) & (t < s + 5.0)
                if m.sum() >= 30:
                    seg = csi[m]
                    X.append(np.concatenate([seg.mean(0), seg.std(0),
                                             np.abs(np.diff(seg, axis=0)).mean(0)]))
                    Y.append(c); S.append(os.path.basename(p)[0]); Bout.append(bi)
                s += 5.0
    return np.array(X), np.array(Y), np.array(S), np.array(Bout)


def loso_acc(X, Y, S, k=5, pca_dim=None, norm_subject=False):
    logo = LeaveOneGroupOut()
    accs = []
    for tr, te in logo.split(X, Y, S):
        if len(set(Y[te])) < 2:
            continue
        Xtr, Xte = X[tr].copy(), X[te].copy()
        if norm_subject:
            # 用训练集里每个被试的均值做归一化 (测试被试用训练集里该被试的均值,
            # 若该被试完全在测试里则用全局均值)
            gm = Xtr.mean(axis=0)
            for s0 in set(S[tr]) | set(S[te]):
                mtr = S[tr] == s0
                mte = S[te] == s0
                if mtr.sum() > 0:
                    mu = Xtr[mtr].mean(axis=0)
                else:
                    mu = gm
                Xtr[mtr] -= mu
                Xte[mte] -= mu
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
        if pca_dim:
            p = PCA(n_components=min(pca_dim, Xtr_s.shape[0] - 1, Xtr_s.shape[1]),
                    random_state=0).fit(Xtr_s)
            Xtr_s, Xte_s = p.transform(Xtr_s), p.transform(Xte_s)
        kn = KNeighborsClassifier(k).fit(Xtr_s, Y[tr])
        accs.append((kn.predict(Xte_s) == Y[te]).mean())
    return np.mean(accs) if accs else float('nan')


def within_subject_bout(X, Y, S, Bout, k=5, pca_dim=None, norm_subject=False):
    accs = []
    for s0 in sorted(set(S)):
        idx = np.where(S == s0)[0]
        groups = collections.defaultdict(list)
        for i in idx:
            groups[(Y[i], Bout[i])].append(i)
        keys = sorted(groups.keys())
        for holdout in range(3):
            te = []
            for j, kk in enumerate(keys):
                if j % 3 == holdout:
                    te.extend(groups[kk])
            te = np.array(te)
            tr = np.setdiff1d(idx, te)
            if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                continue
            Xtr, Xte = X[tr].copy(), X[te].copy()
            if norm_subject:
                mu = Xtr.mean(axis=0)
                Xtr -= mu; Xte -= mu
            sc = StandardScaler().fit(Xtr)
            Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
            if pca_dim:
                p = PCA(n_components=min(pca_dim, Xtr_s.shape[0] - 1, Xtr_s.shape[1]),
                        random_state=0).fit(Xtr_s)
                Xtr_s, Xte_s = p.transform(Xtr_s), p.transform(Xte_s)
            kn = KNeighborsClassifier(k).fit(Xtr_s, Y[tr])
            accs.append((kn.predict(Xte_s) == Y[te]).mean())
    return np.mean(accs) if accs else float('nan')


if __name__ == '__main__':
    X, Y, S, Bout = build()
    print('样本 %d  特征 %d 维  类别 %d' % (len(X), X.shape[1], len(set(Y))))
    print()
    print('%-38s %12s %12s' % ('配置', '被试内(bout)', '跨被试(LOSO)'))
    print('-' * 66)

    cfgs = [
        ('原始 720 维', dict()),
        ('PCA 降维', dict(pca_dim=32)),
        ('被试均值归一化', dict(norm_subject=True)),
        ('被试均值归一化 + PCA32', dict(norm_subject=True, pca_dim=32)),
    ]
    for name, kw in cfgs:
        a = within_subject_bout(X, Y, S, Bout, **kw)
        c = loso_acc(X, Y, S, **kw)
        print('%-38s %11.1f%% %11.1f%%' % (name, a * 100, c * 100))

    print()
    print('(随机基线 7.7%)')
