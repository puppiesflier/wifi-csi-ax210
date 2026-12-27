"""离线诊断 (numpy-only): v7 df_z 活跃概率的平滑/融合对 val AUROC 的影响."""
import os.path as osp

import numpy as np

RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def smooth_by_file(pa, f, e, k, gauss=False):
    out = np.zeros_like(pa)
    half = k // 2
    if gauss:
        xs = np.arange(-half, half + 1)
        w = np.exp(-0.5 * (xs / max(half / 2, 1e-6)) ** 2)
    else:
        w = np.ones(2 * half + 1)
    for fh in np.unique(f):
        ii = np.flatnonzero(f == fh)
        oo = ii[np.argsort(e[ii])]
        p = pa[oo]
        n = len(p)
        cs = np.concatenate([[0.0], np.cumsum(p)])
        res = np.empty(n)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            ww = w[lo - i + half:hi - i + half]
            res[i] = np.sum(p[lo:hi] * ww) / np.sum(ww)
        out[oo] = res
    return out


def main():
    z = np.load(osp.join(RES, 'setting1_v4_val_probs.npz'), allow_pickle=True)
    f, e, s = z['f'], z['e'], z['s']
    act = z['actv'].astype(int)
    pa_z = np.load(osp.join(RES, 'v7_active_val_df_z.npy'))
    pa_v6 = np.zeros(len(f))
    # v6 pa per subject
    z6 = np.load(osp.join(RES, 'setting1_v6_val_probs.npz'), allow_pickle=True)
    D6 = {k: z6[k] for k in z6.files}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        pa_v6[mk] = D6['pa_%d' % sj]
    print('raw z %.4f | raw v6 %.4f' % (auroc(pa_z, act), auroc(pa_v6, act)))
    for k in (1, 5, 9, 15, 21, 31, 41, 61):
        pz = smooth_by_file(pa_z, f, e, k)
        p6 = smooth_by_file(pa_v6, f, e, k)
        print('k=%2d z %.4f | v6 %.4f | avg %.4f | .7z+.3v6 %.4f' % (
            k, auroc(pz, act), auroc(p6, act), auroc(.5 * pz + .5 * p6, act),
            auroc(.7 * pz + .3 * p6, act)))
    for k in (21, 31):
        for g in (True,):
            print('k=%2d gauss z %.4f' % (k, auroc(smooth_by_file(pa_z, f, e, k, g), act)))


if __name__ == '__main__':
    main()
