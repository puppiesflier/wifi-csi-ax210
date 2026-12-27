"""v7 诊断: 活跃 AUROC 基线 (原始/平滑/融合; 仅动作文件)."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402

RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pa_full(D):
    f, e, s = D['f'], D['e'], D['s']
    pa = np.zeros(len(f)); p11 = {}
    acts = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        pa[mk] = D['pa_%d' % sj]
        p11[sj] = (mk, D['p11_%d' % sj])
        acts[sj] = [str(x) for x in D['acts11_%d' % sj]]
    return f, e, s, pa, p11, acts


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    for split_nm, pf4, pf6 in (
            ('val', 'setting1_v4_val_probs.npz', 'setting1_v6_val_probs.npz'),
            ('test', 'setting1_v4_test_probs.npz', 'setting1_v6_test_probs.npz')):
        D4 = V3.load_probs(osp.join(RES, pf4)); D6 = V3.load_probs(osp.join(RES, pf6))
        f, e, s, pa4, _, _ = pa_full(D4); _, _, _, pa6, _, _ = pa_full(D6)
        y = D4['y']; act = D4['actv'].astype(int)
        sel5 = (e % 5 == 4)
        print('\n== %s n=%d core=%.2f sel5=%d ==' % (split_nm, len(f), act.mean(), sel5.sum()))
        for nm, pa in (('v4', pa4), ('v6', pa6), ('mix.7.3', .7 * pa4 + .3 * pa6)):
            for k in (1, 9, 21):
                pas = np.zeros_like(pa)
                for sj in (1, 2, 3):
                    mk = np.flatnonzero(s == sj)
                    if len(mk) == 0:
                        continue
                    pas[mk] = V3.smooth_all(pa[mk], f[mk], e[mk], k)
                nf = np.array([y[i] != 'stand' for i in range(len(f))])
                print('  %-8s k=%2d AUROC all %.4f sel5 %.4f | 仅动作文件 %.4f | 文件级 %.4f | AC-PCK(core-F1) %.4f' % (
                    nm, k, auroc(pas, act), auroc(pas[sel5], act[sel5]),
                    auroc(pas[nf], act[nf]), _file_auroc(pas, f, act),
                    _f1_best(pas[sel5], act[sel5])))


def _file_auroc(pa, f, act):
    fs = []; fl = []
    for fh in np.unique(f):
        m = (f == fh)
        fs.append(pa[m].mean()); fl.append(act[m].max())
    return auroc(fs, fl)


def _f1_best(pa, act):
    best = 0.0
    for th in np.linspace(0.01, 0.9, 90):
        p = pa > th
        tp = (p & (act == 1)).sum()
        fp = (p & (act == 0)).sum()
        fn = ((~p) & (act == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        best = max(best, f1)
    return best


if __name__ == '__main__':
    main()
