"""Setting 1 v10 解码: 用合并训练活跃头 (v10, df_z_rank+b40) 替换/融合门控, val 选配置 test 报告.

复用 exp_setting1_v7_dec.py 的 prep_split / file_decisions / build_P 保证与 v9 同口径:
    v4 路径: tag='v4', agg='p12_mean', tau=0.30
    v9 路径: tag='v9', agg='p12_mean', tau=0.15
    基线门控: v6 pa box21 > 0.70; 最终 val 选 v4=0.10 v9=0.90 -> test 0.9054
本脚本扫描:
    gate 源: v6 / v10 / mix(0.5/0.5) / mix(0.3 v6 + 0.7 v10) / mix(0.7 v6 + 0.3 v10)
    阈值: 0.2..0.9; soft alpha; 按动作分位数门控 (q_a 来自训练文件 core 占比)
    val 选最优 (PCK 优先, 同分看 E1+E3), test 报告.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v7_dec as DEC        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def add_v10(ps_all, split, ks=(21,)):
    D10 = DEC.load_probs(osp.join(RES, 'setting1_v10_%s_probs.npz' % split))
    for sj, ps in ps_all.items():
        mk = ps['mk']
        # 对齐校验: D10 的 f/e/s 与当前 ps 的 fs/es 对应
        fs, es = ps['fs'], ps['es']
        pa10 = D10['pa_%d' % sj].astype('float64')
        assert len(pa10) == len(fs), (sj, len(pa10), len(fs))
        for k in ks:
            ps['sm'][('pa', 'v10', k)] = V3.smooth_all(pa10, fs, es, k)
            ps['sm'][('pa', 'mix50', k)] = 0.5 * ps['sm'][('pa', 'v6', k)] + 0.5 * ps['sm'][('pa', 'v10', k)]
            ps['sm'][('pa', 'mix37', k)] = 0.3 * ps['sm'][('pa', 'v6', k)] + 0.7 * ps['sm'][('pa', 'v10', k)]
            ps['sm'][('pa', 'mix73', k)] = 0.7 * ps['sm'][('pa', 'v6', k)] + 0.3 * ps['sm'][('pa', 'v10', k)]


def get_codes(ps_all, tag, split):
    agg = 'p12_mean'
    tau = 0.30 if tag == 'v4' else 0.15
    out = {}
    for sj, ps in ps_all.items():
        out[sj] = DEC.file_decisions(ps, agg, tau, ('pa', 'v6', 21))[0]
    return out


def build_P_from(ps_all, codes_all, alpha_all):
    P = {}
    for sj, ps in ps_all.items():
        P[sj] = DEC.build_P(ps, codes_all[sj], alpha_all[sj], 'action')
    return P


def sel_arrays(D, rmap):
    f, e, s, y = D['f'], D['e'], D['s'], D['y']
    sel5 = (e % 5 == 4)
    Y = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])]).astype('float32')
    M_ = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
    return sel5, Y, M_, s[sel5], y[sel5]


def assemble(ps_all, P_sj, D, sel5):
    n = int(sel5.sum())
    P = np.zeros((n, 15, 2), dtype='float32')
    f = D['f']; s = D['s']
    map5 = -np.ones(len(f), dtype=int); map5[np.flatnonzero(sel5)] = np.arange(n)
    for sj, ps in ps_all.items():
        mk = ps['mk']; m5 = map5[mk]; valid = m5 >= 0
        P[m5[valid]] = P_sj[sj][valid]
    return P


def alpha_fn(ps, cfg):
    gate, mode = cfg['gate'], cfg['mode']
    key = ('pa', gate, 21)
    pa = ps['sm'][key]
    if mode == 'hard':
        return (pa > cfg['thr']).astype('float32')
    if mode == 'soft':
        lo, hi = cfg['lo'], cfg['hi']
        return np.clip((pa - lo) / max(hi - lo, 1e-6), 0, 1).astype('float32')
    raise ValueError(mode)


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)

    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    lines = []

    def lg(x=''):
        print(x); lines.append(x)

    # 准备 val/test 两套 (v4/v9 概率)
    ctx = {}
    for split, tpl, rest in (('val', tpl_val, rest_val), ('test', tpl_te, rest_te)):
        D4, ps4 = DEC.prep_split('v4', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        D9, ps9 = DEC.prep_split('v9', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        assert np.array_equal(D4['f'], D9['f']) and np.array_equal(D4['e'], D9['e'])
        D10 = DEC.load_probs(osp.join(RES, 'setting1_v10_%s_probs.npz' % split))
        assert np.array_equal(D10['f'], D9['f']) and np.array_equal(D10['e'], D9['e'])
        add_v10(ps4, split); add_v10(ps9, split)
        c4 = get_codes(ps4, 'v4', split); c9 = get_codes(ps9, 'v9', split)
        sel5, Y, M_, S, y = sel_arrays(D9, rmap)
        ctx[split] = dict(D4=D4, ps4=ps4, D9=D9, ps9=ps9, c4=c4, c9=c9,
                          sel5=sel5, Y=Y, M=M_, S=S, y=y)

    def eval_cfg(split, cfg, w4):
        c = ctx[split]
        a4 = {sj: alpha_fn(ps, cfg) for sj, ps in c['ps4'].items()}
        a9 = {sj: alpha_fn(ps, cfg) for sj, ps in c['ps9'].items()}
        P4 = assemble(c['ps4'], build_P_from(c['ps4'], c['c4'], a4), c['D9'], c['sel5'])
        P9 = assemble(c['ps9'], build_P_from(c['ps9'], c['c9'], a9), c['D9'], c['sel5'])
        P = w4 * P4 + (1 - w4) * P9
        r = M.eval_combined(P, c['Y'], c['M'], c['S'], REF)
        return r, P

    # 基线核对
    base_cfg = dict(gate='v6', mode='hard', thr=0.7)
    rv, _ = eval_cfg('val', base_cfg, 0.10)
    rt, _ = eval_cfg('test', base_cfg, 0.10)
    lg('基线 (gate v6 thr .7, w4 .1): val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
        rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))

    # 扫描
    cfgs = []
    for gate in ('v6', 'v10', 'mix50', 'mix37', 'mix73'):
        for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            cfgs.append(dict(gate=gate, mode='hard', thr=thr))
    for gate in ('v10', 'mix50'):
        for lo, hi in ((0.2, 0.8), (0.3, 0.8), (0.3, 0.9), (0.4, 0.9), (0.5, 0.9)):
            cfgs.append(dict(gate=gate, mode='soft', lo=lo, hi=hi))

    rows = []
    for cfg in cfgs:
        for w4 in (0.0, 0.1, 0.2, 0.3):
            rv, _ = eval_cfg('val', cfg, w4)
            rows.append((rv['pck'], rv['e1'] + rv['e3'], cfg, w4, rv))
    rows.sort(key=lambda x: (-x[0], -x[1]))
    lg('\n=== val 最优 15 (gate/thr/alpha, w4) ===')
    for pck, s13, cfg, w4, rv in rows[:15]:
        lg('  %-60s w4=%.1f | val PCK %.4f E1 %.3f E3 %.3f' % (
            str(cfg), w4, rv['pck'], rv['e1'], rv['e3']))

    best = rows[0]
    _, _, bcfg, bw4, brv = best
    rt, Pt = eval_cfg('test', bcfg, bw4)
    lg('\nval 最优: %s w4=%.1f' % (str(bcfg), bw4))
    lg('  val : PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        brv['pck'], brv['mpjpe'], brv['ang'], brv['ang_all'], brv['e1'], brv['e3']))
    lg('  test: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3']))
    # 逐动作
    c = ctx['test']
    for a in sorted(set(c['y'].tolist())):
        m = c['y'] == a
        rr = M.eval_combined(Pt[m], c['Y'][m], c['M'][m], c['S'][m], REF)
        lg('    %-22s n=%3d PCK %.3f E1 %.3f E3 %.3f angA %5.1f' % (
            a, rr['n'], rr['pck'], rr['e1'], rr['e3'], rr['ang']))

    # 另外打印 v10 gate 自身在 val/test 的阈值曲线 (不看 w4, 只报 v9 路径)
    lg('\n=== v10 门控曲线 (仅 v9 路径, w4=0) ===')
    for gate in ('v6', 'v10', 'mix50'):
        for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            cfg = dict(gate=gate, mode='hard', thr=thr)
            rv, _ = eval_cfg('val', cfg, 0.0)
            rt, _ = eval_cfg('test', cfg, 0.0)
            lg('  %-5s thr=%.1f | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
                gate, thr, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))

    with open(osp.join(RES, 'setting1_v10_dec.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
