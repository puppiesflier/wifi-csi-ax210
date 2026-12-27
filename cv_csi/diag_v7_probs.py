"""离线诊断 (numpy-only): v7 val 概率质量 (活跃 AUROC / p12 文件动作准确率)."""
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
            o[i] = np.sum(p[lo:hi] * ww) / ww.sum()
        out[oo] = o
    return out


def smooth_box(prob, fs, es, k=21):
    half = k // 2
    was1 = prob.ndim == 1
    if was1:
        prob = prob[:, None]
    out = np.empty_like(prob)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh); oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); o = np.empty_like(p)
        cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            o[i] = (cs[hi] - cs[lo]) / (hi - lo)
        out[oo] = o
    return out[:, 0] if was1 else out


def main():
    for split_nm in ('val',):
        z = np.load(osp.join(RES, 'setting1_v7_%s_probs.npz' % split_nm), allow_pickle=True)
        D = {k: z[k] for k in z.files}
        f, e, s, y = D['f'], D['e'], D['s'], D['y']
        act = D['core'].astype(int)
        n = len(f)
        pa = np.zeros(n); pa_g = np.zeros(n); pa_b = np.zeros(n)
        pm = np.empty(n, object); ppw = np.empty(n, object)
        for sj in (1, 2, 3):
            mk = np.flatnonzero(s == sj)
            if len(mk) == 0:
                continue
            fs, es = f[mk], e[mk]
            p = D['pa_%d' % sj].astype(np.float64)
            p12 = D['p12_%d' % sj].astype(np.float64)
            acts = [str(x) for x in D['acts12_%d' % sj]]
            pa[mk] = p
            pas_g = smooth_gauss(p, fs, es, 31)
            pas_b = smooth_box(p, fs, es, 21)
            pa_g[mk] = pas_g; pa_b[mk] = pas_b
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                p12s = smooth_box(p12[ii], fs[ii], es[ii], 21)
                pm[mk[ii]] = acts[int(p12s.mean(0).argmax())]
                pw = (p12s * pas_b[ii, None]).sum(0)
                ppw[mk[ii]] = acts[int(pw.argmax())]
        sel5 = (e % 5 == 4)
        print('== v7 %s n=%d core=%.3f ==' % (split_nm, n, act.mean()))
        print('active AUROC: raw %.4f | box21 %.4f | gauss31 %.4f | sel5 gauss31 %.4f' % (
            auroc(pa, act), auroc(pa_b, act), auroc(pa_g, act),
            auroc(pa_g[sel5], act[sel5])))
        print('p12 file acc: mean %.4f | pa_weight %.4f' % (
            float((pm[sel5] == y[sel5]).mean()), float((ppw[sel5] == y[sel5]).mean())))
        for fh in sorted(np.unique(f).tolist()):
            m = (f == fh)
            print('  %-30s gt=%-22s pred_mean=%-20s pa_g=%.3f' % (
                fh, str(y[m][0]), str(pm[m][0]), pa_g[m].mean()))


if __name__ == '__main__':
    main()
