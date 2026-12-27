"""离线诊断 (numpy-only): p12 概率作为活跃/动作门的信号."""
import os.path as osp

import numpy as np

RES = r'D:\WiFi-CSI\results'


def smooth_file(prob, k):
    if k <= 1:
        return prob
    n = len(prob); half = k // 2
    cs = np.concatenate([np.zeros((1, prob.shape[1]), prob.dtype), np.cumsum(prob, 0)], 0)
    out = np.empty_like(prob)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        out[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    for split_nm in ('val', 'test'):
        z = np.load(osp.join(RES, 'setting1_v4_%s_probs.npz' % split_nm), allow_pickle=True)
        D = {k: z[k] for k in z.files}
        f, e, s, y = D['f'], D['e'], D['s'], D['y']
        act = D['actv'].astype(int)
        n = len(f)
        pa_s = np.zeros(n); nonstand = np.zeros(n); cls_p = np.zeros(n)
        for sj in (1, 2, 3):
            mk = np.flatnonzero(s == sj)
            if len(mk) == 0:
                continue
            fs, es = f[mk], e[mk]
            p = D['pa_%d' % sj].astype(np.float64)
            p12 = D['p12_%d' % sj].astype(np.float64)
            acts = sorted([str(x) for x in D['acts11_%d' % sj]] + ['stand'])
            si = acts.index('stand')
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                oo = ii[np.argsort(es[ii])]
                ps = smooth_file(p[oo, None], 21)[:, 0]
                p12s = smooth_file(p12[oo], 21)
                pa_s[mk[oo]] = ps
                nonstand[mk[oo]] = 1.0 - p12s[:, si]
                pv = p12s.mean(0)
                cls_p[mk[oo]] = p12s[:, int(pv.argmax())]
        sel5 = (e % 5 == 4)
        nf = np.array([yy != 'stand' for yy in y])
        print('== %s ==' % split_nm)
        for nm, sc in (('pa_s', pa_s), ('1-p12stand', nonstand), ('p12cls', cls_p),
                       ('pa+nonstand', pa_s + nonstand), ('pa*nonstand', pa_s * nonstand),
                       ('pa*0.5+ns*0.5', .5 * pa_s + .5 * nonstand)):
            print('  %-14s AUROC all %.4f sel5 %.4f | 动作文件 %.4f' % (
                nm, auroc(sc, act), auroc(sc[sel5], act[sel5]), auroc(sc[nf], act[nf])))
        for a in sorted(set(y.tolist())):
            m = (y == a)
            if act[m].sum() in (0, m.sum()):
                continue
            print('    %-20s pa %.3f nonstand %.3f' % (
                a, auroc(pa_s[m], act[m]), auroc(nonstand[m], act[m])))


if __name__ == '__main__':
    main()
