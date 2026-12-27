"""按真实采集协议切段, 检验 CSI 是否含动作信息。

采集协议 (用户补充):
    一次采集 30s
    走动 / 躺下: 25s 开始做, 15s 开始做   -> 2 个 bout, 每个 15s
    其他动作:    25s 开始做, 15s 开始做, 5s 开始做 -> 3 个 bout, 每个 10s

窗口落在单个 bout 内部, 避免跨动作边界的混合。
"""
import numpy as np, glob, os, re, collections
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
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


def windows_for(c, dur, win=5.0):
    out = []
    for bi, st in enumerate(bouts(c)):
        s = st
        while s + win <= dur - 1.0:
            out.append((s, s + win, bi))
            s += win
    return out


def build(pattern):
    X, Y, S, B = [], [], [], []
    kps_by = {}
    for p in sorted(glob.glob(pattern)):
        d = np.load(p, allow_pickle=True)
        if 'kps' not in d:
            continue
        csi, ts, kps = d['csi'], d['ts'], d['kps']
        t = ts - ts[0]
        c = canon(os.path.basename(p))
        step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=2).mean(axis=1)
        for (s, e, bi) in windows_for(c, t[-1]):
            m = (t >= s) & (t < e)
            if m.sum() < 30:
                continue
            seg = csi[m]
            X.append(np.concatenate([seg.mean(0), seg.std(0)]))
            Y.append(c); S.append(os.path.basename(p)[0]); B.append(bi)
            kps_by.setdefault((c, os.path.basename(p)[0]), []).append((s, e, step[m].mean()))
    return np.array(X), np.array(Y), np.array(S), np.array(B), kps_by


def report(X, Y, S, tag='probe'):
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    print('  轮廓系数 %.4f' % silhouette_score(Xs, Y, sample_size=min(400, len(X))))
    logo = LeaveOneGroupOut()
    accs = []
    for tr, te in logo.split(X, Y, S):
        kn = KNeighborsClassifier(5).fit(Xs[tr], Y[tr])
        accs.append((kn.predict(Xs[te]) == Y[te]).mean())
    print('  留一被试 13类: %5.1f%%   (随机 %.1f%%)' % (np.mean(accs) * 100, 100 / 13))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    a2 = []
    for tr, te in skf.split(X, Y):
        kn = KNeighborsClassifier(5).fit(Xs[tr], Y[tr])
        a2.append((kn.predict(Xs[te]) == Y[te]).mean())
    print('  被试内随机5折: %5.1f%%' % (np.mean(a2) * 100))


if __name__ == '__main__':
    X, Y, S, B, kps_by = build(r'D:\WiFi-CSI\usb_camera\*.npz')
    print('=== 按真实 bout 结构切段 (5s 窗口) ===')
    print('段数 %d' % len(X))
    report(X, Y, S)

    print()
    print('=== 各动作各 bout 的关键点运动量 (验证切分对齐) ===')
    agg = collections.defaultdict(list)
    for (c, s0), lst in kps_by.items():
        for (s, e, v) in lst:
            agg[(c, s0)].append(v)
    byb = collections.defaultdict(list)
    for (c, s0), vs in agg.items():
        byb[c].append(np.mean(vs))
    for c in sorted(byb):
        print('  %-8s 运动量 %.5f' % (c, np.mean(byb[c])))
