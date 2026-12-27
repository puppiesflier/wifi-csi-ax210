"""离线诊断 (numpy-only): 文件级 CSI 汇总特征 + 同受试者 kNN (留一文件), 看动作/走姿可分性."""
import os
import os.path as osp
import random

import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def load_meta():
    recs = []
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.npz'):
                continue
            recs.append(dict(file=fn, action=act, subject=int(fn[0]),
                             path=osp.join(d, fn)))
    return recs


def split_files(files, seed=42):
    files = sorted(files)
    n = len(files)
    n_tr = int(np.floor(0.7 * n)); n_va = int(np.floor(0.15 * n))
    idx = list(range(n)); rng = random.Random(seed); rng.shuffle(idx)
    return (set(files[i] for i in idx[:n_tr]),
            set(files[i] for i in idx[n_tr:n_tr + n_va]),
            set(files[i] for i in idx[n_tr + n_va:]))


def file_feats(path):
    z = np.load(path, allow_pickle=True)
    A = np.abs(z['csi']).astype(np.float64)   # (T,192)
    T, C = A.shape
    mu = A.mean(0); sd = A.std(0) + 1e-6
    qs = np.quantile(A, [0.1, 0.5, 0.9], axis=0)             # (3,192)
    Ac = A - mu
    # 差分
    D = np.abs(np.diff(A, axis=0)).mean(0)                    # (192,)
    # 自相关 (lag 5,10,20)
    acs = []
    for lag in (5, 10, 20):
        v = (Ac[:-lag] * Ac[lag:]).mean(0) / (sd ** 2 + 1e-6)
        acs.append(v)
    # 频段能量占比 (逐通道)
    F = np.abs(np.fft.rfft(Ac * np.hanning(T)[:, None], axis=0)) ** 2
    fr = np.fft.rfftfreq(T, d=1 / 20.0)
    bands = [(0.15, 0.6), (0.6, 1.2), (1.2, 2.5), (2.5, 5.0), (5.0, 10.0)]
    tot = F[(fr >= 0.1) & (fr < 10.0)].sum(0) + 1e-9
    bs = []
    for lo, hi in bands:
        m = (fr >= lo) & (fr < hi)
        bs.append(np.log(F[m].sum(0) / tot + 1e-6))
    # 跨通道时间能量轨迹统计: 每帧平均 absdiff 的均值/标准差/分位
    e = np.abs(np.diff(A, axis=0)).mean(1)
    et = [e.mean(), e.std(), np.quantile(e, .1), np.quantile(e, .5), np.quantile(e, .9)]
    feat = np.concatenate([mu, sd, qs.ravel(), D, np.stack(acs).ravel(),
                           np.stack(bs).ravel(), np.array(et)])
    return feat


def main():
    recs = load_meta()
    tr, va, te = split_files([r['file'] for r in recs])
    trva = [r for r in recs if r['file'] in (tr | va)]
    X = np.stack([file_feats(r['path']) for r in trva])
    y = np.array([r['action'] for r in trva])
    s = np.array([r['subject'] for r in trva])
    f = np.array([r['file'] for r in trva])
    print('features', X.shape, 'files', len(trva))
    for metric in ('euclid', 'cosine'):
        for k in (1, 3, 5):
            correct = 0; tot = 0
            conf = []
            for i in range(len(trva)):
                sj = s[i]
                m = (s == sj); m[i] = False
                Xtr = X[m]; ytr = y[m]
                mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
                a = (X[i] - mu) / sd
                B = (Xtr - mu) / sd
                if metric == 'cosine':
                    a = a / (np.linalg.norm(a) + 1e-9)
                    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
                    d = 1 - B @ a
                else:
                    d = np.linalg.norm(B - a[None], axis=1)
                idx = np.argsort(d)[:k]
                votes = ytr[idx]
                pred = max(set(votes.tolist()), key=list(votes).count)
                correct += (pred == y[i]); tot += 1
                conf.append((f[i], sj, y[i], pred, ytr[idx[0]]))
            acc = correct / tot
            print('%s k=%d: accuracy %.3f' % (metric, k, acc))
            if k == 1 and metric == 'euclid':
                for fh, sj, gt, pred, nn in conf:
                    if gt in ('left_and_right_walk', 'front_walk', 'lie') or pred != gt:
                        print('   %-30s s%d gt=%-20s pred=%-20s nn=%s' % (
                            fh, sj, gt, pred, nn))


if __name__ == '__main__':
    main()
