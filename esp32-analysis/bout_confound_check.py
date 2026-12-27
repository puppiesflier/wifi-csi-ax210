"""三个决定性检验, 决定方案走向。

T1 混淆检查: bout 序号是否可从 CSI 预测?
    走动/躺下 = 2 个 bout, 其他 = 3 个 bout。
    如果 bout 序号可预测, 而 bout 数又和动作类别相关,
    那么"被试内 46.6%"就是靠这个混淆项刷出来的, 必须重估。

T2 跨被试抢救尝试:
    (a) 逐段自归一化 (推理时用当前会话自身统计量, 部署可行)
    (b) 只用时序形状特征 (差分/比值), 去掉绝对幅度
    (c) 每板单独归一化后拼接

T3 路线判定: 加噪关键点还能不能分类动作?
    按老师要求走"降级姿态模型 -> 坐标 -> 动作"这条路线,
    前提是降级模型输出的坐标必须保留足够的动作信息。
    这里模拟不同 PCK 水平下的坐标噪声, 看动作准确率怎么塌。
"""
import numpy as np, glob, os, re, collections
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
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


def load():
    out = []
    for p in sorted(glob.glob(r'D:\WiFi-CSI\usb_camera\*.npz')):
        d = np.load(p, allow_pickle=True)
        if 'kps' not in d:
            continue
        csi, ts, kps = d['csi'], d['ts'], d['kps']
        t = ts - ts[0]
        c = canon(os.path.basename(p))
        for bi, st in enumerate(bouts(c)):
            s = st
            while s + 5.0 <= t[-1] - 1.0:
                m = (t >= s) & (t < s + 5.0)
                if m.sum() >= 30:
                    out.append(dict(csi=csi[m], kps=kps[m], t=(t[m][0] + t[m][-1]) / 2,
                                    subj=os.path.basename(p)[0], action=c, bout=bi,
                                    file=os.path.basename(p)))
                s += 5.0
    return out


# ---------------- T1 混淆检查 ----------------
def t1_confound(rows):
    print('=== T1 混淆检查: bout 序号能否从 CSI 预测? ===')
    X, B, S, Y = [], [], [], []
    for r in rows:
        seg = r['csi']
        X.append(np.concatenate([seg.mean(0), seg.std(0)]))
        B.append(r['bout']); S.append(r['subj']); Y.append(r['action'])
    X = np.array(X); B = np.array(B); S = np.array(S); Y = np.array(Y)
    # bout 数与动作类别的关系
    cnt = collections.Counter()
    for a in set(Y):
        cnt[a] = len(set(B[Y == a]))
    print('  每个动作的 bout 数:', dict(sorted(cnt.items())))
    # 静止文件: 3 个 bout, 但"静止"整个文件都是静止的
    # 用被试内 bout 划分来预测 bout 序号
    accs = []
    for s0 in sorted(set(S)):
        idx = np.where(S == s0)[0]
        skf_groups = collections.defaultdict(list)
        for i in idx:
            skf_groups[(Y[i], B[i])].append(i)
        keys = sorted(skf_groups.keys())
        for ho in range(3):
            te = []
            for j, kk in enumerate(keys):
                if j % 3 == ho:
                    te.extend(skf_groups[kk])
            te = np.array(te); tr = np.setdiff1d(idx, te)
            if len(set(B[te])) < 2 or len(set(B[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), B[tr])
            accs.append((kn.predict(sc.transform(X[te])) == B[te]).mean())
    print('  被试内预测 bout 序号: %5.1f%%  (随机 %.1f%%)'
          % (np.mean(accs) * 100, 100 / len(set(B))))
    print('  -> 若明显高于随机, 说明"文件内时间位置"泄漏了动作类别')
    print()


# ---------------- T2 跨被试抢救 ----------------
def feats(r, mode):
    seg = r['csi']
    if mode == 'abs':
        return np.concatenate([seg.mean(0), seg.std(0)])
    if mode == 'selfnorm':
        z = (seg - seg.mean(0)) / (seg.std(0) + 1e-6)
        return np.concatenate([z.mean(0), z.std(0)])
    if mode == 'temporal':
        d = np.diff(seg, axis=0)
        dd = d / (np.abs(d).mean(0) + 1e-6)
        return np.concatenate([d.mean(0), d.std(0), np.abs(dd).mean(0)])
    if mode == 'perboard':
        f = []
        for b in range(3):
            bs = seg[:, b * 80:b * 80 + 64]
            f.append(bs.mean(0) / (bs.mean(0).mean() + 1e-6))
            f.append(bs.std(0) / (bs.mean(0).mean() + 1e-6))
        return np.concatenate(f)
    raise ValueError(mode)


def t2_rescue(rows):
    print('=== T2 跨被试抢救尝试 ===')
    for mode in ['abs', 'selfnorm', 'temporal', 'perboard']:
        X = np.array([feats(r, mode) for r in rows])
        Y = np.array([r['action'] for r in rows]); S = np.array([r['subj'] for r in rows])
        logo = LeaveOneGroupOut(); accs = []
        for tr, te in logo.split(X, Y, S):
            if len(set(Y[te])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            accs.append((kn.predict(sc.transform(X[te])) == Y[te]).mean())
        # 被试内 bout 划分
        Bout = np.array([r['bout'] for r in rows]); File = np.array([r['file'] for r in rows])
        accs2 = []
        for s0 in sorted(set(S)):
            idx = np.where(S == s0)[0]
            grp = collections.defaultdict(list)
            for i in idx:
                grp[(Y[i], Bout[i])].append(i)
            keys = sorted(grp.keys())
            for ho in range(3):
                te = []
                for j, kk in enumerate(keys):
                    if j % 3 == ho:
                        te.extend(grp[kk])
                te = np.array(te); tr = np.setdiff1d(idx, te)
                if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
                accs2.append((kn.predict(sc.transform(X[te])) == Y[te]).mean())
        print('  %-10s 维%4d | 被试内(bout) %5.1f%% | 跨被试 %5.1f%%'
              % (mode, X.shape[1], np.mean(accs2) * 100, np.mean(accs) * 100))
    print('  (随机基线 7.7%)')
    print()


# ---------------- T3 加噪关键点 ----------------
def t3_noisy_kp(rows):
    print('=== T3 路线判定: 加噪关键点 -> 动作准确率 ===')
    print('  模拟降级姿态模型输出的坐标误差, 看动作分类能撑到什么水平')
    print()
    # 关键点语义特征
    def kp_feat(kps):
        sh, hip = kps[:, 2], kps[:, 12]
        lh, rh = kps[:, 13], kps[:, 14]
        v = np.diff(kps, axis=0, prepend=kps[:1])
        sp = np.linalg.norm(v, axis=2)
        return np.stack([
            np.arctan2(sh[:, 1] - hip[:, 1], sh[:, 0] - hip[:, 0]),
            np.linalg.norm(sh - hip, axis=1),
            kps[:, :, 0].max(1) - kps[:, :, 0].min(1),
            kps[:, :, 1].max(1) - kps[:, :, 1].min(1),
            sp.mean(1), sp.std(1),
            hip[:, 1] - np.minimum(lh[:, 1], rh[:, 1]),
            (kps[:, 4, 1] < kps[:, 2, 1]).astype(float),
            (kps[:, 8, 1] < kps[:, 2, 1]).astype(float),
            kps[:, 2, 1] - kps[:, 5, 1],
        ], axis=1)

    Y = np.array([r['action'] for r in rows]); S = np.array([r['subj'] for r in rows])
    Bout = np.array([r['bout'] for r in rows])
    torso_len = []
    for r in rows:
        k = r['kps']
        torso_len.append(np.median(np.linalg.norm(k[:, 2] - k[:, 12], axis=1)))


    def kp_summary(kps):
        """把 (T,15,2) 的关键点序列压成一个定长向量 (mean + std over time)。"""
        f = kp_feat(kps)
        return np.concatenate([f.mean(axis=0), f.std(axis=0)])
    torso_len = np.array(torso_len)

    print('  %-10s %14s %14s' % ('噪声/躯干', '被试内(bout)', '跨被试(LOSO)'))
    for noise_ratio in [0.0, 0.1, 0.2, 0.3, 0.5]:
        rng = np.random.default_rng(0)
        Xs = []
        for r, tl in zip(rows, torso_len):
            k = r['kps'].copy()
            k += rng.normal(0, noise_ratio * tl, k.shape)
            Xs.append(kp_summary(k))
        X = np.array(Xs)
        # 被试内 bout
        accs = []
        for s0 in sorted(set(S)):
            idx = np.where(S == s0)[0]
            grp = collections.defaultdict(list)
            for i in idx:
                grp[(Y[i], Bout[i])].append(i)
            keys = sorted(grp.keys())
            for ho in range(3):
                te = []
                for j, kk in enumerate(keys):
                    if j % 3 == ho:
                        te.extend(grp[kk])
                te = np.array(te); tr = np.setdiff1d(idx, te)
                if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
                accs.append((kn.predict(sc.transform(X[te])) == Y[te]).mean())
        # 跨被试
        logo = LeaveOneGroupOut(); a2 = []
        for tr, te in logo.split(X, Y, S):
            if len(set(Y[te])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(5).fit(sc.transform(X[tr]), Y[tr])
            a2.append((kn.predict(sc.transform(X[te])) == Y[te]).mean())
        print('  %-10.1f %13.1f%% %13.1f%%' % (noise_ratio, np.mean(accs) * 100, np.mean(a2) * 100))
    print('  (随机基线 7.7%)')


if __name__ == '__main__':
    rows = load()
    print('样本 %d' % len(rows))
    print()
    t1_confound(rows)
    t2_rescue(rows)
    t3_noisy_kp(rows)
