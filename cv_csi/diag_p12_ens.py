"""离线诊断 (numpy-only): v4 与 v7 的 p12 概率集成后的文件级动作准确率."""
import os.path as osp

import numpy as np

RES = r'D:\WiFi-CSI\results'


def smooth_box(prob, fs, es, k=21):
    half = k // 2
    out = np.empty_like(prob)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh); oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); o = np.empty_like(p)
        cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            o[i] = (cs[hi] - cs[lo]) / (hi - lo)
        out[oo] = o
    return out


def get_p12(D, sj, f, e, k=21):
    mk = np.flatnonzero(D['s'] == sj)
    fs, es = f[mk], e[mk]
    if ('acts12_%d' % sj) in D:
        acts = [str(x) for x in D['acts12_%d' % sj]]
    else:
        acts = sorted([str(x) for x in D['acts11_%d' % sj]] + ['stand'])
    p12 = smooth_box(D['p12_%d' % sj].astype(np.float64), fs, es, k)
    return mk, fs, p12, acts


def main():
    for split in ('val', 'test'):
        Ds = {}
        for tag in ('v4', 'v7'):
            z = np.load(osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split)),
                        allow_pickle=True)
            Ds[tag] = {k: z[k] for k in z.files}
        f, e, s, y = Ds['v4']['f'], Ds['v4']['e'], Ds['v4']['s'], Ds['v4']['y']
        n = len(f)
        pred = {k: np.empty(n, object) for k in ('v4', 'v7', 'avg', 'sumlog')}
        for sj in (1, 2, 3):
            mk, fs, p4, acts = get_p12(Ds['v4'], sj, f, e)
            _, _, p7, acts7 = get_p12(Ds['v7'], sj, f, e)
            assert acts == acts7
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                for nm, sc in (('v4', p4[ii].mean(0)), ('v7', p7[ii].mean(0)),
                               ('avg', .5 * (p4[ii].mean(0) + p7[ii].mean(0))),
                               ('sumlog', np.log(np.clip(p4[ii], 1e-9, 1)).mean(0) +
                                np.log(np.clip(p7[ii], 1e-9, 1)).mean(0))):
                    pred[nm][mk[ii]] = acts[int(sc.argmax())]
        sel5 = (e % 5 == 4)
        print('== %s ==' % split)
        for nm in pred:
            m = sel5 & (y != 'stand')
            acc = float((pred[nm][sel5] == y[sel5]).mean())
            acca = float((pred[nm][m] == y[m]).mean())
            print('  %-6s file acc all %.4f | action-only %.4f' % (nm, acc, acca))
        if split == 'test':
            for fh in sorted(np.unique(f).tolist()):
                m = (f == fh)
                print('   %-28s gt=%-20s v4=%-15s v7=%-15s avg=%-15s' % (
                    fh, str(y[m][0]), pred['v4'][m][0], pred['v7'][m][0], pred['avg'][m][0]))


if __name__ == '__main__':
    main()
