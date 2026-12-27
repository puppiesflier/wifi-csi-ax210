"""Setting 1 v7 诊断: PCK 误差分解 (真值/预测 动作 x 真值/预测 活跃门控) on test."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v4b as V4B           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    tpl_v = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_v = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_t = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_t = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    for split_nm, recs_sp, tpl, rest in (('val', val, tpl_v, rest_v),
                                         ('test', test, tpl_t, rest_t)):
        print('\n================ %s ================' % split_nm)
        # 组合: 真值/预测 动作 x 真值/预测 活跃
        e_idx = [e for r in recs_sp for e in range(4, len(r['kps']), 5)]
        f_idx = [r['file'] for r in recs_sp for e in range(4, len(r['kps']), 5)]
        y_idx = [r['action'] for r in recs_sp for e in range(4, len(r['kps']), 5)]
        s_idx = [r['subject'] for r in recs_sp for e in range(4, len(r['kps']), 5)]
        Ys = np.stack([rmap[ff]['kps'][ee] for ff, ee in zip(f_idx, e_idx)]).astype('float32')
        Ms = np.stack([rmap[ff]['label_mask'][ee] for ff, ee in zip(f_idx, e_idx)])
        S = np.array(s_idx); y = np.array(y_idx)
        core = np.stack([V4.core_mask(rmap[ff]['kps'], REF[int(ss)], yy)[int(ee)]
                         for ff, ee, ss, yy in zip(f_idx, e_idx, s_idx, y_idx)])

        def build(act_mode, gate_mode, probs=None, thr=0.7, k=21):
            P = np.zeros((len(f_idx), 15, 2), dtype='float32')
            # per-file predicted action (v4b default config)
            pred_act = {}
            pred_gate = {}
            if probs is not None:
                f, e, s = probs['f'], probs['e'], probs['s']
                for sj in (1, 2, 3):
                    mk = np.flatnonzero(s == sj)
                    if len(mk) == 0:
                        continue
                    pa = probs['pa_%d' % sj].astype('float64')
                    p11 = probs['p11_%d' % sj].astype('float64')
                    acts11 = [str(x) for x in probs['acts11_%d' % sj]]
                    fs, es = f[mk], e[mk]
                    pas = V3.smooth_all(pa, fs, es, k)
                    p11s = V3.smooth_all(p11, fs, es, k)
                    for fh in np.unique(fs):
                        ii = np.flatnonzero(fs == fh)
                        pw = (p11s[ii] * pas[ii, None]).sum(0)
                        pw = pw / max(pw.sum(), 1e-9)
                        sc = np.sort(pw)[::-1]
                        margin = sc[0] - sc[1]
                        if margin < 0.3:
                            pred_act[fh] = 'stand'
                        else:
                            pred_act[fh] = acts11[int(pw.argmax())]
                        for jj in ii:
                            pred_gate[(str(fs[jj]), int(es[jj]))] = bool(pas[jj] > thr)
            for i, (ff, ss, yy) in enumerate(zip(f_idx, s_idx, y_idx)):
                a = yy if act_mode == 'true' else pred_act[ff]
                if a == 'stand':
                    P[i] = rest[(ss, 'stand')]
                    continue
                if gate_mode == 'true':
                    g = bool(core[i])
                elif gate_mode == 'pred':
                    g = bool(pred_gate.get((str(ff), int(e_idx[i])), False))
                elif gate_mode == 'all':
                    g = True
                elif gate_mode == 'none':
                    g = False
                if g:
                    P[i] = tpl.get((ss, a), tpl[(ss, 'stand')])
                else:
                    P[i] = rest.get((ss, a), rest[(ss, 'stand')]) if a == 'lie' else rest[(ss, 'stand')]
            return P

        Dtec = V3.load_probs(osp.join(RES, 'setting1_v4_test_probs.npz')) if split_nm == 'test' else \
            V3.load_probs(osp.join(RES, 'setting1_v4_val_probs.npz'))
        combos = [
            ('stand only', 'true', 'none', None),
            ('true act + true gate', 'true', 'true', None),
            ('true act + pred gate', 'true', 'pred', Dtec),
            ('pred act + true gate', 'pred', 'true', Dtec),
            ('pred act + pred gate', 'pred', 'pred', Dtec),
            ('true act + all gate', 'true', 'all', None),
            ('pred act + none gate', 'pred', 'none', Dtec),
        ]
        res = {}
        for nm, am, gm, pr in combos:
            P = build(am, gm, pr)
            r = M.eval_combined(P, Ys, Ms, S, REF)
            res[nm] = (P, r)
            print('  %-24s PCK %.4f MPE %.4f angA %5.2f E1 %.3f E3 %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3']))
        for a in sorted(set(y.tolist())):
            m = (y == a)
            print('   %-22s n=%3d' % (a, m.sum()), end='')
            for nm, _, _, _ in combos:
                P, _ = res[nm]
                rr = M.eval_combined(P[m], Ys[m], Ms[m], S[m], REF)
                print(' | %s %.3f' % (nm.split(' + ')[0][:9], rr['pck']), end='')
            print()
        # 预测动作分布
        Ppred = build('pred', 'true', Dtec)
        fn = []
        for ff in set(f_idx):
            ii = [i for i, x in enumerate(f_idx) if x == ff]
            fa = y[ii[0]]
            # recover pred act by comparing? just recompute quickly
        print()


if __name__ == '__main__':
    main()
