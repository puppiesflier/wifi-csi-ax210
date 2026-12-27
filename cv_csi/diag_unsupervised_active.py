"""诊断: 无监督文件内相对基线得分 与 core 标签的 AUROC (含 left_lift)."""
import os
import os.path as osp
import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def smooth_box(prob, fh, es, k=21):
    out = np.empty_like(prob)
    for f in np.unique(fh):
        ii = np.flatnonzero(fh == f); oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); half = k // 2
        cs = np.concatenate([[0.0], np.cumsum(p)]); o = np.empty(n)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            o[i] = (cs[hi] - cs[lo]) / (hi - lo)
        out[oo] = o
    return out


def score_file(amp):
    """返回逐窗口得分 (base 特征 576), 以文件首尾 15 窗为静息锚点."""
    A = np.abs(amp).astype('float32')
    T = len(A)
    F = []
    for e in range(19, T):
        seg = A[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    F = np.stack(F)
    es = np.arange(19, T)
    edge = np.concatenate([F[:15], F[-15:]], 0)
    base = edge.mean(0)
    sd = np.maximum(F.std(0), 1e-3)
    z = (F - base) / sd
    sc_all = np.sqrt((z ** 2).mean(1))
    sc_mean = np.sqrt((z[:, :192] ** 2).mean(1))
    sc_std = np.sqrt((z[:, 192:384] ** 2).mean(1))
    sc_motion = np.sqrt((z[:, 384:] ** 2).mean(1))
    return es, sc_all.astype(float), sc_mean.astype(float), sc_std.astype(float), sc_motion.astype(float)


def main():
    path_map = {}
    for act in os.listdir(NEW):
        d = osp.join(NEW, act)
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith('.npz'):
                    path_map[fn] = osp.join(d, fn)
    for split in ('val', 'test'):
        z = {k: v for k, v in np.load(osp.join(RES, 'setting1_v4_%s_probs.npz' % split),
                                      allow_pickle=True).items()}
        f, e, y = z['f'], z['e'], z['y']
        act = z['actv'].astype(int)
        esc = {k: np.zeros(len(f)) for k in ('all', 'mean', 'std', 'motion')}
        keymap = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
        for fh in np.unique(f):
            es, sa, sm, ss, smo = score_file(np.load(path_map[str(fh)])['csi'])
            for nm, sc in (('all', sa), ('mean', sm), ('std', ss), ('motion', smo)):
                for ee, v in zip(es, sc):
                    esc[nm][keymap[(str(fh), int(ee))]] = v
        print('== %s overall AUROC ==' % split)
        sel = (e % 5 == 4)
        for nm in esc:
            v = smooth_box(esc[nm], f, e, 21)
            print('  %-7s raw %.4f smooth21 %.4f sel5 %.4f' % (
                nm, auroc(esc[nm], act), auroc(v, act), auroc(v[sel], act[sel])))
        # per action for best variants
        for nm in ('all', 'mean', 'std', 'motion'):
            v = smooth_box(esc[nm], f, e, 21)
            row = []
            for a in sorted(set(y.tolist())):
                m = y == a
                if act[m].sum() in (0, m.sum()):
                    row.append('%s:--' % a[:6])
                else:
                    row.append('%s:%.2f' % (a[:6], auroc(v[m], act[m])))
            print('  %-7s' % nm, ' '.join(row))


if __name__ == '__main__':
    main()
