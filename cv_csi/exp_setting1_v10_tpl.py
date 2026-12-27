"""Setting 1 v10 模板估计变体: 均值/中位数/截尾均值/核心帧比例/极值模板 (val 选, test 报)."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v7_dec as DEC        # noqa: E402
import exp_setting1_v10_dec as D10       # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def stat_pose(x, mode):
    """x: (n,15,2)."""
    if mode == 'mean':
        return x.mean(0)
    if mode == 'median':
        return np.median(x, 0)
    if mode == 'trim':
        d = np.linalg.norm(x - np.median(x, 0)[None], axis=-1).mean(1)
        o = np.argsort(d)
        n = len(x)
        lo = int(0.2 * n); hi = max(lo + 1, int(0.9 * n))
        return x[o[lo:hi]].mean(0)
    if mode == 'extreme':
        d = np.linalg.norm(x - np.median(x, 0)[None], axis=-1).mean(1)
        o = np.argsort(d)[::-1]
        n = len(x); k = max(1, int(0.3 * n))
        return x[o[:k]].mean(0)
    raise ValueError(mode)


def build_tpl(recs, REF, fac=0.4, mode='mean', rest_mode=None):
    tpl, rest = {}, {}
    for subj in (1, 2, 3):
        ref_sub = REF[subj]
        for a in sorted(set(r['action'] for r in recs if r['subject'] == subj)):
            ks_t, ks_r = [], []
            for r in recs:
                if r['subject'] != subj or r['action'] != a:
                    continue
                if a == 'stand':
                    ks_t.append(stat_pose(r['kps'], mode))
                    ks_r.append(r['kps'].mean(0))
                    continue
                cm = V4.core_mask(r['kps'], ref_sub, a, fac)
                if cm.sum() >= 5:
                    ks_t.append(stat_pose(r['kps'][cm], mode))
                nm = ~cm
                if nm.sum() >= 5:
                    ks_r.append(stat_pose(r['kps'][nm], 'median' if rest_mode == 'median' else 'mean'))
            if not ks_t:
                ks_t = [r['kps'].mean(0) for r in recs
                        if r['subject'] == subj and r['action'] == a] or [ref_sub]
            tpl[(subj, a)] = np.stack(ks_t).mean(0)
            rest[(subj, a)] = np.stack(ks_r).mean(0) if ks_r else ref_sub
    if rest_mode == 'stand':
        # 所有动作的 rest 都用该受试者 stand 模板
        for subj in (1, 2, 3):
            if (subj, 'stand') in tpl:
                for a in sorted(set(k[1] for k in tpl if k[0] == subj)):
                    rest[(subj, a)] = tpl[(subj, 'stand')]
    return tpl, rest


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)

    variants = [
        ('mean', dict(fac=0.4, mode='mean', rest_mode=None)),
        ('median', dict(fac=0.4, mode='median', rest_mode=None)),
        ('trim', dict(fac=0.4, mode='trim', rest_mode=None)),
        ('extreme', dict(fac=0.4, mode='extreme', rest_mode=None)),
        ('fac03', dict(fac=0.3, mode='mean', rest_mode=None)),
        ('fac05', dict(fac=0.5, mode='mean', rest_mode=None)),
        ('rest_stand', dict(fac=0.4, mode='mean', rest_mode='stand')),
        ('rest_median', dict(fac=0.4, mode='mean', rest_mode='median')),
    ]
    lines = []

    def lg(x=''):
        print(x); lines.append(x)

    def eval_split(split, tpl, rest, w4=0.10):
        D4, ps4 = DEC.prep_split('v4', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        D9, ps9 = DEC.prep_split('v9', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        sel5, Y, M_, S, y = D10.sel_arrays(D9, rmap)
        Ps = {}
        for tag, ps, tau in (('4', ps4, 0.30), ('9', ps9, 0.15)):
            P_sj = {}
            for sj, p in ps.items():
                codes = DEC.file_decisions(p, 'p12_mean', tau, ('pa', 'v6', 21))[0]
                al = (p['sm'][('pa', 'v6', 21)] > 0.7).astype('float32')
                P_sj[sj] = DEC.build_P(p, codes, al, 'action')
            Ps[tag] = D10.assemble(ps, P_sj, D9, sel5)
        P = w4 * Ps['4'] + (1 - w4) * Ps['9']
        return M.eval_combined(P, Y, M_, S, REF), M.eval_combined(Ps['9'], Y, M_, S, REF)

    rows = []
    for nm, kw in variants:
        tpl_v, rest_v = build_tpl(train, REF, **kw)
        tpl_t, rest_t = build_tpl(train + val, REF, **kw)
        rv, rv9 = eval_split('val', tpl_v, rest_v)
        rt, rt9 = eval_split('test', tpl_t, rest_t)
        lg('%-12s | val PCK %.4f E1 %.3f E3 %.3f (v9 %.4f) | test PCK %.4f E1 %.3f E3 %.3f (v9 %.4f)' % (
            nm, rv['pck'], rv['e1'], rv['e3'], rv9['pck'],
            rt['pck'], rt['e1'], rt['e3'], rt9['pck']))
        rows.append((rv['pck'], nm, rv, rt))
    rows.sort(key=lambda x: -x[0])
    lg('\nval 最优: %s | val %.4f test %.4f' % (rows[0][1], rows[0][2]['pck'], rows[0][3]['pck']))
    with open(osp.join(RES, 'setting1_v10_tpl.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
