"""对比 v4/v6/v7/v8 活跃头概率在 val/test 的 AUROC (overall + per-action)."""
import os.path as osp
import numpy as np

RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def smooth_gauss(prob, fs, es, k=31):
    sigma = max(k / 4.0, 1e-6); half = k // 2
    xs = np.arange(-half, half + 1); w = np.exp(-0.5 * (xs / sigma) ** 2)
    out = np.empty_like(prob)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh); oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); o = np.empty_like(p)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            ww = w[lo - i + half:hi - i + half]
            o[i] = (p[lo:hi] * ww).sum() / ww.sum()
        out[oo] = o
    return out


def pa_full(z, n, s):
    pa = np.zeros(n)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        pa[mk] = z['pa_%d' % sj]
    return pa


def main():
    for split in ('val', 'test'):
        D = {t: {k: v for k, v in np.load(
            osp.join(RES, 'setting1_%s_%s_probs.npz' % (t, split)),
            allow_pickle=True).items()} for t in ('v4', 'v6', 'v7', 'v8')}
        f, e, s, y = D['v4']['f'], D['v4']['e'], D['v4']['s'], D['v4']['y']
        core = D['v4']['core'].astype(int) if 'core' in D['v4'] else D['v4']['actv'].astype(int)
        sel5 = (e % 5 == 4)
        nf = np.array([yy != 'stand' for yy in y])
        print('== %s (n=%d, sel5=%d) ==' % (split, len(f), sel5.sum()))
        for t in ('v4', 'v6', 'v7', 'v8'):
            pa = pa_full(D[t], len(f), s)
            pg = np.empty_like(pa)
            for fh in np.unique(f):
                ii = np.flatnonzero(f == fh)
                pg[ii] = smooth_gauss(pa[ii], f[ii], e[ii], 31)
            print('  %-3s raw %.4f | gauss31 %.4f | sel5 %.4f | 动作文件 %.4f' % (
                t, auroc(pa, core), auroc(pg, core), auroc(pg[sel5], core[sel5]),
                auroc(pg[nf], core[nf])))
            per = []
            for a in sorted(set(y.tolist())):
                m = y == a
                if core[m].sum() in (0, m.sum()):
                    continue
                per.append('%s:%.2f' % (a[:8], auroc(pg[m], core[m])))
            print('      ' + ' '.join(per))
        # file-level action acc for v8
        if 'p12_1' in D['v8']:
            ok = []
            for sj in (1, 2, 3):
                mk = np.flatnonzero(s == sj)
                acts = [str(x) for x in D['v8']['acts12_%d' % sj]]
                p12 = D['v8']['p12_%d' % sj]
                for fh in np.unique(f[mk]):
                    ii_local = np.flatnonzero(f[mk] == fh)
                    gi = mk[ii_local]
                    p = p12[ii_local].mean(0)
                    pred = acts[int(p.argmax())]
                    ok.append(pred == str(y[gi][0]))
            print('  v8 p12 file acc (all files incl stand): %.3f' % np.mean(ok))


if __name__ == '__main__':
    main()
