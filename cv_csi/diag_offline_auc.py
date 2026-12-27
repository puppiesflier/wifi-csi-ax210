"""离线诊断 (numpy-only): 用动作概率做活跃门的 AUROC 对比."""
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


def smooth_file(prob, e, k):
    if k <= 1:
        return prob
    n = len(e)
    out = np.empty_like(prob)
    half = k // 2
    cs = np.concatenate([np.zeros((1,) + prob.shape[1:], prob.dtype),
                         np.cumsum(prob, 0)], 0)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        out[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def main():
    for split_nm, tag, pf in (('val', 'v4', 'setting1_v4_val_probs.npz'),
                              ('val', 'v6', 'setting1_v6_val_probs.npz'),
                              ('test', 'v4', 'setting1_v4_test_probs.npz'),
                              ('test', 'v6', 'setting1_v6_test_probs.npz')):
        z = np.load(osp.join(RES, pf), allow_pickle=True)
        D = {k: z[k] for k in z.files}
        f, e, s, y = D['f'], D['e'], D['s'], D['y']
        act = D['actv'].astype(int)
        n = len(f)
        pa = np.zeros(n); mx = np.zeros(n); cls_p = np.zeros(n); ent = np.zeros(n)
        for sj in (1, 2, 3):
            mk = np.flatnonzero(s == sj)
            if len(mk) == 0:
                continue
            fs, es = f[mk], e[mk]
            p = D['pa_%d' % sj].astype(np.float64)
            p11 = D['p11_%d' % sj].astype(np.float64)
            ords = {fh: ii[np.argsort(es[ii])] for fh in np.unique(fs)
                    for ii in [np.flatnonzero(fs == fh)]}
            pas = np.zeros(len(mk)); p11s = np.zeros_like(p11)
            for fh, oo in ords.items():
                pas[oo] = smooth_file(p[oo, None], es[oo], 21)[:, 0]
                p11s[oo] = smooth_file(p11[oo], es[oo], 21)
            pa[mk] = pas
            mx[mk] = p11s.max(1)
            ent[mk] = -(p11s * np.log(np.clip(p11s, 1e-9, 1))).sum(1)
            for fh, oo in ords.items():
                pv = p11s[oo].mean(0)
                cls_p[mk[oo]] = p11s[oo, int(pv.argmax())]
        sel5 = (e % 5 == 4)
        nf = np.array([yy != 'stand' for yy in y])
        print('== %s %s ==' % (split_nm, tag))
        for nm, sc in (('pa_s', pa), ('max_p11', mx), ('cls_p11', cls_p), ('neg_ent', -ent),
                       ('pa+cls', pa + cls_p), ('pa*cls', pa * cls_p)):
            print('  %-10s AUROC all %.4f sel5 %.4f | 动作文件 %.4f' % (
                nm, auroc(sc, act), auroc(sc[sel5], act[sel5]), auroc(sc[nf], act[nf])))
        # 逐动作
        for a in sorted(set(y.tolist())):
            m = (y == a)
            if act[m].sum() in (0, m.sum()):
                continue
            print('    %-20s pa %.3f cls_p %.3f max %.3f' % (
                a, auroc(pa[m], act[m]), auroc(cls_p[m], act[m]), auroc(mx[m], act[m])))


if __name__ == '__main__':
    main()
