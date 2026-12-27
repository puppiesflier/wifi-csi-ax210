"""离线诊断 (numpy-only): v7 与 v6 活跃概率融合 (val 选 w; test 仅报告)."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
from diag_v7_probs import auroc, smooth_gauss  # noqa: E402

RES = r'D:\WiFi-CSI\results'


def load_pa(tag, split):
    z = np.load(osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split)), allow_pickle=True)
    f, e, s = z['f'], z['e'], z['s']
    pa = np.zeros(len(f))
    pg = np.zeros(len(f))
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        p = z['pa_%d' % sj].astype(np.float64)
        pa[mk] = p
        pg[mk] = smooth_gauss(p, f[mk], e[mk], 31)
    key_act = 'core' if 'core' in z.files else 'actv'
    return f, e, s, pa, pg, z['y'], z[key_act].astype(int)


def main():
    for split in ('val', 'test'):
        f, e, s, pa7, pg7, y, act = load_pa('v7', split)
        _, _, _, pa6, pg6, _, _ = load_pa('v6', split)
        sel5 = (e % 5 == 4)
        print('== %s ==' % split)
        print('weights by prob avg (gauss31):')
        for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 1.0):
            p = w * pg7 + (1 - w) * pg6
            print('  w7=%.2f AUROC all %.4f sel5 %.4f' % (
                w, auroc(p, act), auroc(p[sel5], act[sel5])))
        # 几何平均/秩平均
        rk = np.empty_like(pg7)
        for x, out in ((pg7, rk),):
            o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x))
        rk7 = r / max(len(r) - 1, 1)
        o = np.argsort(pg6, kind='mergesort'); r6 = np.empty(len(pg6)); r6[o] = np.arange(len(pg6))
        rk6 = r6 / max(len(r6) - 1, 1)
        for w in (0.4, 0.5, 0.6):
            p = w * rk7 + (1 - w) * rk6
            print('  rank w7=%.2f AUROC all %.4f sel5 %.4f' % (
                w, auroc(p, act), auroc(p[sel5], act[sel5])))
        if split == 'test':
            p = 0.5 * pg7 + 0.5 * pg6
            for a in sorted(set(y.tolist())):
                m = (y == a)
                if act[m].sum() in (0, m.sum()):
                    continue
                print('    %-22s v7 %.3f v6 %.3f mix %.3f' % (
                    a, auroc(pg7[m], act[m]), auroc(pg6[m], act[m]), auroc(p[m], act[m])))


if __name__ == '__main__':
    main()
