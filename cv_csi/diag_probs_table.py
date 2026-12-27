"""离线诊断 (numpy-only): v4/v5/v6 概率文件的活跃 AUROC / 文件级动作准确率."""
import os.path as osp

import numpy as np

RES = r'D:\WiFi-CSI\results'


def smooth_file(prob, k):
    if k <= 1:
        return prob
    n = len(prob)
    half = k // 2
    cs = np.concatenate([np.zeros((1,) + prob.shape[1:], prob.dtype),
                         np.cumsum(prob, 0)], 0)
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


def eval_tag(split_nm, tag):
    z = np.load(osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split_nm)),
                allow_pickle=True)
    D = {k: z[k] for k in z.files}
    f, e, s, y = D['f'], D['e'], D['s'], D['y']
    act = D['actv'].astype(int)
    n = len(f)
    pa = np.zeros(n); cls_file = np.empty(n, object); cls_w_file = np.empty(n, object)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        p = D['pa_%d' % sj].astype(np.float64)
        p11 = D['p11_%d' % sj].astype(np.float64)
        acts = [str(x) for x in D['acts11_%d' % sj]]
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            oo = ii[np.argsort(es[ii])]
            ps = smooth_file(p[oo, None], 21)[:, 0]
            p11s = smooth_file(p11[oo], 21)
            pa[mk[oo]] = ps
            cls_file[mk[oo]] = acts[int(p11s.mean(0).argmax())]
            pw = (p11s * ps[:, None]).sum(0)
            cls_w_file[mk[oo]] = acts[int(pw.argmax())]
    sel5 = (e % 5 == 4)
    nf = np.array([yy != 'stand' for yy in y])
    print('== %s %s: AUROC s21 %.4f sel5 %.4f | 文件级动作 acc mean %.3f pawn %.3f' % (
        split_nm, tag, auroc(pa, act), auroc(pa[sel5], act[sel5]),
        float((cls_file[sel5] == y[sel5]).mean()),
        float((cls_w_file[sel5] == y[sel5]).mean())))
    # 逐文件 test: walk/关键
    if split_nm == 'test':
        for fh in sorted(np.unique(f).tolist()):
            m = (f == fh)
            if m.sum() == 0:
                continue
            print('    %-30s gt=%-20s pred_mean=%-18s pred_pawn=%-18s pa=%.3f' % (
                fh, str(y[m][0]), cls_file[m][0], cls_w_file[m][0], pa[m].mean()))
    return f, e, s, y, pa, cls_file, cls_w_file


def main():
    for split_nm in ('val', 'test'):
        for tag in ('v4', 'v5', 'v6'):
            try:
                eval_tag(split_nm, tag)
            except Exception as ex:
                print('skip', split_nm, tag, ex)


if __name__ == '__main__':
    main()
