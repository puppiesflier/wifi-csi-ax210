"""决定性诊断: CSI 里到底有没有动作信息?

上一版 T1 设计有误(留一动作时测试集只有单一类别, 必然全错), 换三个干净的测试:

  A. 被试内, 按【bout】划分  -> 同一动作的不同 bout 分到训练/测试, 无同 bout 泄漏
  B. 被试内, 按【段】划分    -> 段级随机, 会有相邻段泄漏 (乐观上界)
  C. 跨被试 (LOSO)          -> 最严格, 测陌生人泛化

如果 A 显著高于随机 -> CSI 里有动作信息, 只是跨被试迁移差 (方案: 域适应 / 补采统一站位)
如果 A 也接近随机       -> 这批 CSI 确实不含动作信息 (必须补采)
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


def build():
    X, Y, S, Bout, File = [], [], [], [], []
    for p in sorted(glob.glob(r'D:\WiFi-CSI\usb_camera\*.npz')):
        d = np.load(p, allow_pickle=True)
        if 'kps' not in d:
            continue
        csi, ts = d['csi'], d['ts']
        t = ts - ts[0]
        c = canon(os.path.basename(p))
        fn = os.path.basename(p)
        for bi, st in enumerate(bouts(c)):
            s = st
            while s + 5.0 <= t[-1] - 1.0:
                m = (t >= s) & (t < s + 5.0)
                if m.sum() >= 30:
                    seg = csi[m]
                    X.append(np.concatenate([seg.mean(0), seg.std(0),
                                             np.abs(np.diff(seg, axis=0)).mean(0)]))
                    Y.append(c); S.append(fn[0]); Bout.append(bi); File.append(fn)
                s += 5.0
    return (np.array(X), np.array(Y), np.array(S), np.array(Bout), np.array(File))


def knn_eval(X, Y, tr, te, k=5):
    sc = StandardScaler().fit(X[tr])
    kn = KNeighborsClassifier(k).fit(sc.transform(X[tr]), Y[tr])
    return (kn.predict(sc.transform(X[te])) == Y[te]).mean()


if __name__ == '__main__':
    X, Y, S, Bout, File = build()
    print('样本 %d  特征 %d 维  类别 %d  被试 %s' % (len(X), X.shape[1], len(set(Y)), sorted(set(S))))
    print()

    # ---- A. 被试内, 按 bout 划分 (无同 bout 泄漏) ----
    print('=== A. 被试内, 按 bout 划分 (同动作不同 bout 分到训练/测试) ===')
    accsA = []
    for s0 in sorted(set(S)):
        m = S == s0
        idx = np.where(m)[0]
        # 按 (动作, bout) 分组, 轮流取一组当测试
        groups = collections.defaultdict(list)
        for i in idx:
            groups[(Y[i], Bout[i])].append(i)
        keys = sorted(groups.keys())
        for holdout in range(len(keys)):
            te = []
            for j, kk in enumerate(keys):
                if j % 3 == holdout % 3:
                    te.extend(groups[kk])
            te = np.array(te)
            tr = np.setdiff1d(idx, te)
            if len(set(Y[te])) < 2 or len(set(Y[tr])) < 2:
                continue
            accsA.append(knn_eval(X, Y, tr, te))
    print('  加权平均准确率: %5.1f%%   (随机 %.1f%%)' % (np.mean(accsA) * 100, 100 / 13))

    # ---- B. 被试内, 段级随机 5 折 (乐观上界, 含泄漏) ----
    print()
    print('=== B. 被试内, 段级随机 5 折 (含相邻段泄漏 = 乐观上界) ===')
    accsB = []
    for s0 in sorted(set(S)):
        m = np.where(S == s0)[0]
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        for tr, te in skf.split(X[m], Y[m]):
            tr, te = m[tr], m[te]
            accsB.append(knn_eval(X, Y, tr, te))
    print('  平均准确率: %5.1f%%   (随机 %.1f%%)' % (np.mean(accsB) * 100, 100 / 13))

    # ---- C. 跨被试 ----
    print()
    print('=== C. 跨被试 LOSO (最严格) ===')
    logo = LeaveOneGroupOut()
    accsC = []
    for tr, te in logo.split(X, Y, S):
        if len(set(Y[te])) < 2:
            continue
        accsC.append(knn_eval(X, Y, tr, te))
    print('  平均准确率: %5.1f%%   (随机 %.1f%%)' % (np.mean(accsC) * 100, 100 / 13))

    print()
    print('=== 判定 ===')
    if np.mean(accsA) > 0.20:
        print('  A(%.1f%%) >> 随机 -> CSI 含动作信息, 瓶颈是跨被试迁移' % (np.mean(accsA) * 100))
        print('  方案: 补采统一站位 + 域适应, 优先做站位标准化')
    elif np.mean(accsA) > 0.12:
        print('  A(%.1f%%) 略高于随机 -> 动作信息微弱, 需补采 + 更强模型' % (np.mean(accsA) * 100))
    else:
        print('  A(%.1f%%) 不高于随机 -> 这批 CSI 不含可用动作信息' % (np.mean(accsA) * 100))
        print('  方案: 必须补采(固定摆位/加大幅度), 同时走姿态语义路线')
