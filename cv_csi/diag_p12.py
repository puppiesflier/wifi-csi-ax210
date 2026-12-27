"""离线诊断 (numpy-only): 12 类分类器 (含 stand, 全部窗口) 的文件级动作准确率."""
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


def main():
    for split_nm in ('val', 'test'):
        for tag in ('v4', 'v6'):
            pf = osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split_nm))
            z = np.load(pf, allow_pickle=True)
            if 'p12_1' not in z.files:
                print('no p12 in', pf); continue
            D = {k: z[k] for k in z.files}
            f, e, s, y = D['f'], D['e'], D['s'], D['y']
            n = len(f)
            pred_mean = np.empty(n, object); pred_pa = np.empty(n, object)
            pa = np.zeros(n)
            for sj in (1, 2, 3):
                mk = np.flatnonzero(s == sj)
                if len(mk) == 0:
                    continue
                fs, es = f[mk], e[mk]
                p12 = D['p12_%d' % sj].astype(np.float64)
                p = D['pa_%d' % sj].astype(np.float64)
                acts = sorted([str(x) for x in D['acts11_%d' % sj]] + ['stand'])
                for fh in np.unique(fs):
                    ii = np.flatnonzero(fs == fh)
                    oo = ii[np.argsort(es[ii])]
                    p12s = smooth_file(p12[oo], 21)
                    ps = smooth_file(p[oo, None], 21)[:, 0]
                    pa[mk[oo]] = ps
                    pred_mean[mk[oo]] = acts[int(p12s.mean(0).argmax())]
                    pw = (p12s * ps[:, None]).sum(0)
                    pred_pa[mk[oo]] = acts[int(pw.argmax())]
            sel5 = (e % 5 == 4)
            print('== %s %s p12: file acc mean %.3f pa_w %.3f (v11 ref: v4 .516/.516, v6 .433/.383 test)' % (
                split_nm, tag,
                float((pred_mean[sel5] == y[sel5]).mean()),
                float((pred_pa[sel5] == y[sel5]).mean())))
            if split_nm == 'test':
                for fh in sorted(np.unique(f).tolist()):
                    m = (f == fh)
                    print('   %-30s gt=%-20s p12mean=%-18s p12pa=%-18s pa=%.3f' % (
                        fh, str(y[m][0]), pred_mean[m][0], pred_pa[m][0], pa[m].mean()))


if __name__ == '__main__':
    main()
