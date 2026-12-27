"""Setting 1 v10 门控/聚合补充: AND/OR 门控 + top-k 文件聚合 (val 选, test 报)."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v7_dec as DEC        # noqa: E402
import exp_setting1_v10_dec as D10       # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def codes_topk(ps, tau, k=20):
    fs = ps['fs']; p12s = ps['sm'][('p12', 21)]
    codes = np.zeros(len(fs), dtype=int)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        p = p12s[ii]
        if len(ii) > k:
            conf = p.max(1)
            ii = ii[np.argsort(conf)[::-1][:k]]
        sc = p12s[ii].mean(0); o = np.argsort(sc)[::-1]
        margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        if margin < tau:
            pred = ps['si']
        codes[np.flatnonzero(fs == fh)] = pred
    return codes


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    ctx = {}
    for split, tpl, rest in (('val', tpl_val, rest_val), ('test', tpl_te, rest_te)):
        D4, ps4 = DEC.prep_split('v4', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        D9, ps9 = DEC.prep_split('v9', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        D10.add_v10(ps4, split); D10.add_v10(ps9, split)
        c4 = D10.get_codes(ps4, 'v4', split); c9 = D10.get_codes(ps9, 'v9', split)
        c4t = {sj: codes_topk(ps, 0.30, 20) for sj, ps in ps4.items()}
        c9t = {sj: codes_topk(ps, 0.15, 20) for sj, ps in ps9.items()}
        sel5, Y, M_, S, y = D10.sel_arrays(D9, rmap)
        ctx[split] = dict(D9=D9, ps4=ps4, ps9=ps9, c4=c4, c9=c9, c4t=c4t, c9t=c9t,
                          sel5=sel5, Y=Y, M=M_, S=S, y=y)

    def run(split, alpha_kind, a, b, topk=False, w4=0.10):
        c = ctx[split]
        P4s, P9s = {}, {}
        for tag, ps in (('4', c['ps4']), ('9', c['ps9'])):
            c4 = c['c4t'] if topk else c['c4']
            c9 = c['c9t'] if topk else c['c9']
            codes = c4 if tag == '4' else c9
            P_sj = {}
            for sj, p in ps.items():
                v6 = p['sm'][('pa', 'v6', 21)]; v10 = p['sm'][('pa', 'v10', 21)]
                if alpha_kind == 'and':
                    al = ((v6 > a) & (v10 > b)).astype('float32')
                elif alpha_kind == 'or':
                    al = ((v6 > a) | (v10 > b)).astype('float32')
                else:
                    al = (v6 > a).astype('float32')
                P_sj[sj] = DEC.build_P(p, codes[sj], al, 'action')
            P = D10.assemble(ps, P_sj, c['D9'], c['sel5'])
            if tag == '4':
                P4s = P
            else:
                P9s = P
        P = w4 * P4s + (1 - w4) * P9s
        return M.eval_combined(P, c['Y'], c['M'], c['S'], REF)

    rows = []
    # 基线
    rv = run('val', 'hard', 0.7, 0.0); rt = run('test', 'hard', 0.7, 0.0)
    print('baseline v6>.7 w4=.1: val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
        rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
    # AND / OR 扫描
    for kind in ('and', 'or'):
        for a in (0.3, 0.4, 0.5, 0.6, 0.7):
            for b in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                rv = run('val', kind, a, b)
                rows.append((rv['pck'], rv['e1'] + rv['e3'], kind, a, b, False, rv))
    # top-k 聚合 (v6>.7)
    for topk in (True,):
        rv = run('val', 'hard', 0.7, 0.0, topk=True)
        rt = run('test', 'hard', 0.7, 0.0, topk=True)
        print('top20 聚合 (v6>.7): val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
        rows.append((rv['pck'], rv['e1'] + rv['e3'], 'hard', 0.7, 0.0, True, rv))
    rows.sort(key=lambda x: (-x[0], -x[1]))
    print('\nval 最优 10:')
    for pck, s13, kind, a, b, topk, rv in rows[:10]:
        print('  %s a=%.1f b=%.1f topk=%s | val PCK %.4f E1 %.3f E3 %.3f' % (
            kind, a, b, topk, rv['pck'], rv['e1'], rv['e3']))
    _, _, kind, a, b, topk, rv = rows[0]
    rt = run('test', kind, a, b, topk=topk)
    print('val 最优 -> test: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3']))


if __name__ == '__main__':
    main()
