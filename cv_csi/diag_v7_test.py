"""离线诊断 (numpy-only): v7 test 概率质量与 walk 误判细节."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
from diag_v7_probs import auroc, smooth_gauss, smooth_box  # noqa: E402

RES = r'D:\WiFi-CSI\results'


def main():
    z = np.load(osp.join(RES, 'setting1_v7_test_probs.npz'), allow_pickle=True)
    D = {k: z[k] for k in z.files}
    f, e, s, y = D['f'], D['e'], D['s'], D['y']
    act = D['core'].astype(int)
    n = len(f)
    pa = np.zeros(n); pa_g = np.zeros(n); pm = np.empty(n, object)
    p12_list = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        p = D['pa_%d' % sj].astype(np.float64)
        p12 = D['p12_%d' % sj].astype(np.float64)
        acts = [str(x) for x in D['acts12_%d' % sj]]
        pa[mk] = p
        pag = smooth_gauss(p, fs, es, 31)
        pa_g[mk] = pag
        p12s_all = smooth_box(p12, fs, es, 21)
        p12_list[sj] = (mk, fs, es, p12s_all, acts)
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            pm[mk[ii]] = acts[int(p12s_all[ii].mean(0).argmax())]
    sel5 = (e % 5 == 4)
    print('== v7 test n=%d core=%.3f ==' % (n, act.mean()))
    print('active AUROC: raw %.4f | gauss31 %.4f | sel5 gauss31 %.4f' % (
        auroc(pa, act), auroc(pa_g, act), auroc(pa_g[sel5], act[sel5])))
    print('p12 file acc: mean %.4f' % float((pm[sel5] == y[sel5]).mean()))
    # 对比 v6/v4 AUROC
    for tag in ('v4', 'v6'):
        zz = np.load(osp.join(RES, 'setting1_%s_test_probs.npz' % tag), allow_pickle=True)
        Dd = {k: zz[k] for k in zz.files}
        p0 = np.zeros(n); pg = np.zeros(n)
        for sj in (1, 2, 3):
            mk = np.flatnonzero(Dd['s'] == sj)
            p0[mk] = Dd['pa_%d' % sj]
            pg[mk] = smooth_gauss(p0[mk], Dd['f'][mk], Dd['e'][mk], 31) if False else 0
        # 需要逐受试者平滑
        pg = np.zeros(n)
        for sj in (1, 2, 3):
            mk = np.flatnonzero(Dd['s'] == sj)
            pg[mk] = smooth_gauss(p0[mk], Dd['f'][mk], Dd['e'][mk], 31)
        print('%s test active AUROC: raw %.4f | gauss31 %.4f' % (
            tag, auroc(p0, act), auroc(pg, act)))
    for a in sorted(set(y.tolist())):
        m = (y == a)
        if act[m].sum() in (0, m.sum()):
            print('  %-22s core=%.2f pa_g=%.3f' % (a, act[m].mean(), pa_g[m].mean()))
        else:
            print('  %-22s core=%.2f AUROC(gauss31) %.3f pa_g(act) %.3f pa_g(rest) %.3f' % (
                a, act[m].mean(), auroc(pa_g[m], act[m]),
                pa_g[m & (act == 1)].mean(), pa_g[m & (act == 0)].mean()))
    print('逐文件:')
    for fh in sorted(np.unique(f).tolist()):
        m = (f == fh); sj = int(s[m][0])
        mk, fs, es, p12s_all, acts = p12_list[sj]
        # locate indices of this file within subject arrays
        # global indices of file
        gi = np.flatnonzero(f == fh)
        # build mapping global->subject position
        pos = {int(g): k for k, g in enumerate(mk)}
        sp = np.array([pos[int(g)] for g in gi])
        sc = p12s_all[sp].mean(0)
        o = np.argsort(sc)[::-1]
        top3 = ' '.join('%s:%.2f' % (acts[i], sc[i]) for i in o[:3])
        margin = sc[o[0]] - sc[o[1]]
        print('  %-28s s%d gt=%-20s pred=%-18s margin %.3f pa_g %.3f | %s' % (
            fh, sj, str(y[m][0]), str(pm[m][0]), margin, pa_g[m].mean(), top3))


if __name__ == '__main__':
    main()
