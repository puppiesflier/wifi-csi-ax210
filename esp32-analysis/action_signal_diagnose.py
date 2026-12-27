"""诊断: 动作信息在 CSI 里到底存不存在?

关键分辨: 是"CSI 里根本没有动作信息", 还是"动作信息被被试差异/站位差异淹没"。

三个测试, 逐级放开:
  T1 同一被试内, 按【文件】划分  -> 一个动作的文件 vs 另一个动作的文件, 零泄漏
  T2 跨被试, 但先做个体均值归一化 -> 消除被试级偏移后再测
  T3 跨被试, 原始              -> 最严格

如果 T1 高而 T3 低 -> 动作信息存在, 被试差异是主要障碍 (方案应做域适应)
如果 T1 也低     -> 这批 CSI 确实不含动作信息 (必须补采)
"""
import numpy as np, glob, os, re, collections
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import silhouette_score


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


def load_all():
    """每个 (被试, 动作) 取一个 5s 窗口, 提取文件级特征。"""
    rows = []
    for p in sorted(glob.glob(r'D:\WiFi-CSI\usb_camera\*.npz')):
        d = np.load(p, allow_pickle=True)
        if 'kps' not in d:
            continue
        csi, ts, kps = d['csi'], d['ts'], d['kps']
        t = ts - ts[0]
        c = canon(os.path.basename(p))
        s0 = os.path.basename(p)[0]
        # 取每个 bout 中间 3 秒
        for bi, st in enumerate(bouts(c)):
            a, b = st + 1.0, st + 4.0
            m = (t >= a) & (t < b)
            if m.sum() < 30:
                continue
            seg = csi[m]
            # 文件级特征: 每板分开统计 (不混在一起, 保留板间差异)
            feats = []
            for bi2 in range(3):
                b3 = seg[:, bi2 * 80:bi2 * 80 + 64]
                feats.append(b3.mean(0))
                feats.append(b3.std(0))
            # 时序形状: 差分的均值/标准差
            d2 = np.diff(seg, axis=0)
            feats.append(np.abs(d2).mean(0))
            rows.append(dict(subj=s0, action=c, file=os.path.basename(p), bout=bi,
                             feat=np.concatenate(feats),
                             kp_motion=float(np.linalg.norm(
                                 np.diff(kps, axis=0, prepend=kps[:1]), axis=2).mean())))
    return rows


def test(X, Y, groups, name):
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    sil = silhouette_score(Xs, Y, sample_size=min(400, len(X)))
    # 分组留一
    logo = LeaveOneGroupOut()
    accs = []
    for tr, te in logo.split(X, Y, groups):
        if len(set(Y[te])) < 2:
            continue
        kn = KNeighborsClassifier(5).fit(Xs[tr], Y[tr])
        accs.append((kn.predict(Xs[te]) == Y[te]).mean())
    lg = LogisticRegression(max_iter=3000, C=0.5).fit(Xs, Y)
    print('  %-34s 轮廓 %+.4f  分组留一 %5.1f%%  逻辑回归(自评) %5.1f%%'
          % (name, sil, np.mean(accs) * 100 if accs else float('nan'),
             lg.score(Xs, Y) * 100))
    return np.mean(accs) if accs else float('nan')


if __name__ == '__main__':
    rows = load_all()
    X = np.array([r['feat'] for r in rows])
    Y = np.array([r['action'] for r in rows])
    S = np.array([r['subj'] for r in rows])
    print('样本 %d (每被试×动作×bout 一个窗口)  特征 %d 维  类别 %d  被试 %s'
          % (len(X), X.shape[1], len(set(Y)), sorted(set(S))))
    print()

    print('=== T1 同一被试内, 按文件划分 (零泄漏, 最能反映"动作信息是否存在") ===')
    for s0 in sorted(set(S)):
        m = S == s0
        if len(set(Y[m])) < 2:
            continue
        # 留一动作: 拿一个动作的文件当测试, 其余动作当训练
        accs = []
        for a in sorted(set(Y[m])):
            te = m & (Y == a)
            tr = m & (Y != a)
            if te.sum() == 0 or len(set(Y[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            kn = KNeighborsClassifier(3).fit(sc.transform(X[tr]), Y[tr])
            accs.append((kn.predict(sc.transform(X[te])) == Y[te]).mean())
        print('  被试%s 留一动作: %5.1f%%  (随机 %.1f%%)  n=%d'
              % (s0, np.mean(accs) * 100, 100 / len(set(Y[m])), m.sum()))

    print()
    print('=== T2/T3 跨被试 ===')
    test(X, Y, S, 'T3 跨被试 (原始)')

    # T2: 减去每个被试的均值 (消除被试级偏移)
    X2 = X.copy()
    for s0 in set(S):
        m = S == s0
        X2[m] = X[m] - X[m].mean(axis=0)
    test(X2, Y, S, 'T2 跨被试 (被试均值归一化后)')

    print()
    print('=== 对照: 关键点运动量特征 (证明动作语义确实存在) ===')
    Xk = np.array([[r['kp_motion']] for r in rows])
    test(Xk, Y, S, '关键点运动量 跨被试')
