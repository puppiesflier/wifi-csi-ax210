"""检查文件级 CSI 周期性/频谱特征是否可区分 walk 与 front_walk/turn/lie."""
import os
import os.path as osp
import random
import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def split_files(files, seed=42):
    files = sorted(files); n = len(files)
    n_tr = int(np.floor(0.7 * n)); n_va = int(np.floor(0.15 * n))
    idx = list(range(n)); rng = random.Random(seed); rng.shuffle(idx)
    return set(files[i] for i in idx[:n_tr]) | set(files[i] for i in idx[n_tr:n_tr + n_va])


def feats(path):
    z = np.load(path, allow_pickle=True)
    A = np.abs(z['csi']).astype(np.float64)
    T = len(A)
    # 逐通道去均值
    X = A - A.mean(0)
    # 平均幅度轨迹 / 能量轨迹
    e = np.abs(np.diff(A, axis=0)).mean(1)
    e = e - e.mean();
    # Welch 平均功率谱 (分段 64 帧)
    seg = 64; hop = 32
    w = np.hanning(seg)
    Ps = []
    for st in range(0, max(T - seg + 1, 1), hop):
        x = A[st:st + seg]
        if len(x) < seg:
            break
        x = (x - x.mean(0)) * w[:, None]
        F = np.abs(np.fft.rfft(x, axis=0)) ** 2
        Ps.append(F.mean(1))
    P = np.mean(Ps, 0) if Ps else np.zeros(seg // 2 + 1)
    fr = np.fft.rfftfreq(seg, d=1 / 20.0)
    tot = P[(fr > 0.1) & (fr < 8)].sum() + 1e-9
    bands = [(0.15, 0.5), (0.5, 1.0), (1.0, 1.8), (1.8, 3.0), (3.0, 5.0), (5.0, 8.0)]
    bp = [P[(fr >= a) & (fr < b)].sum() / tot for a, b in bands]
    m = (fr > 0.2) & (fr < 4.0)
    pk = fr[m][P[m].argmax()]
    # 能量轨迹自相关峰 (寻找周期)
    ec = e - e.mean()
    ac = np.correlate(ec, ec, 'full')[len(ec) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(10, min(61, len(ac)))
    acpk = ac[lags].max() if len(lags) else 0
    aclag = int(lags[ac[lags].argmax()]) if len(lags) else 0
    return np.array(bp + [pk, acpk, aclag / 20.0, e.std(), A.mean(), A.std()])


def main():
    rows = []
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.npz'):
                continue
            rows.append((fn, act, feats(osp.join(d, fn))))
    trva = split_files([r[0] for r in rows])
    sel = [r for r in rows if r[0] in trva]
    acts = ['left_and_right_walk', 'front_walk', 'left_turn', 'right_turn', 'lie', 'squat']
    names = ['b.15-.5', 'b.5-1', 'b1-1.8', 'b1.8-3', 'b3-5', 'b5-8', 'peakf', 'acpk', 'aclag', 'estd']
    print('%-22s n  ' % 'action' + ' '.join('%8s' % n for n in names[:10]))
    for a in acts:
        X = np.stack([r[2] for r in sel if r[1] == a])
        print('%-22s %2d ' % (a, len(X)) + ' '.join('%8.3f' % X[:, j].mean() for j in range(10)))
    # 单特征分布对比
    for j in range(10):
        Xw = np.array([r[2][j] for r in sel if r[1] == 'left_and_right_walk'])
        Xf = np.array([r[2][j] for r in sel if r[1] == 'front_walk'])
        Xo = np.array([r[2][j] for r in sel if r[1] in ('left_turn', 'right_turn', 'lie', 'squat')])
        print('%-10s walk %.3f [%.3f,%.3f] | front %.3f | others %.3f [%.3f,%.3f]' % (
            names[j], Xw.mean(), Xw.min(), Xw.max(), Xf.mean(), Xo.mean(), Xo.min(), Xo.max()))


if __name__ == '__main__':
    main()
