"""v7 离线解码对比: 用 p12 (12类, 全窗口训练) 做文件级动作共识 + 活跃门控, val 选配置 test 报告.

特征/概率来源可指定:
    --probs v4,v6      (可加 v7)
    --gate v4,v6,mix   (活跃概率来源)
产物: results/setting1_v7_dec_preds.npz, 日志 results/setting1_v7_dec.log
"""
import argparse
import itertools
import os.path as osp
import sys
import time

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def smooth_gauss(prob, fs, es, k=31, sigma=None):
    sigma = sigma or max(k / 4.0, 1e-6)
    half = k // 2
    xs = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (xs / sigma) ** 2)
    was1d = prob.ndim == 1
    if was1d:
        prob = prob[:, None]
    out = np.empty_like(prob)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        oo = ii[np.argsort(es[ii])]
        p = prob[oo]
        n = len(p)
        o = np.empty_like(p)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            ww = w[lo - i + half:hi - i + half]
            o[i] = (p[lo:hi] * ww[:, None]).sum(0) / ww.sum()
        out[oo] = o
    return out[:, 0] if was1d else out


def prep_split(tag, split, rmap, REF, tpl, rest, gate_srcs, ks=(9, 21), pa_mode='box'):
    """返回每个受试者的预处理数据结构."""
    D = load_probs(osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split)))
    D6 = load_probs(osp.join(RES, 'setting1_v6_%s_probs.npz' % split))
    D7 = load_probs(osp.join(RES, 'setting1_v7_%s_probs.npz' % split)) \
        if 'v7' in gate_srcs else None
    D8 = load_probs(osp.join(RES, 'setting1_v8_%s_probs.npz' % split)) \
        if 'v8' in gate_srcs else None
    f, e, s, y = D['f'], D['e'], D['s'], D['y']
    out = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        if ('acts12_%d' % sj) in D:
            acts12 = [str(x) for x in D['acts12_%d' % sj]]
            acts11 = [a for a in acts12 if a != 'stand']
        else:
            acts11 = [str(x) for x in D['acts11_%d' % sj]]
            acts12 = sorted(acts11 + ['stand'])
        si = acts12.index('stand')
        p12 = D['p12_%d' % sj].astype('float64')
        has_p11 = ('p11_%d' % sj) in D
        p11 = D['p11_%d' % sj].astype('float64') if has_p11 else None
        pa_v4 = D['pa_%d' % sj].astype('float64')
        pa_v6 = D6['pa_%d' % sj].astype('float64')
        # 平滑
        sm = {}
        for k in ks:
            sm[('p12', k)] = V3.smooth_all(p12, fs, es, k)
            if has_p11:
                sm[('p11', k)] = V3.smooth_all(p11, fs, es, k)
            for src in gate_srcs:
                if src == 'v4':
                    pa = pa_v4
                elif src == 'v6':
                    pa = pa_v6
                elif src == 'v7':
                    pa = D7['pa_%d' % sj].astype('float64')
                elif src == 'v8':
                    pa = D8['pa_%d' % sj].astype('float64')
                elif src == 'mix':
                    pa = .7 * pa_v4 + .3 * pa_v6
                else:
                    raise ValueError(src)
                if pa_mode == 'gauss':
                    sm[('pa', src, k)] = smooth_gauss(pa, fs, es, 31)
                else:
                    sm[('pa', src, k)] = V3.smooth_all(pa, fs, es, k)
        # 模板表
        tpl_arr = np.stack([rest[(sj, 'stand')] if a == 'stand'
                            else tpl.get((sj, a), rest[(sj, 'stand')]) for a in acts12])
        rest_lie = np.stack([rest[(sj, 'stand')] if a != 'lie'
                             else rest.get((sj, 'lie'), rest[(sj, 'stand')])
                             for a in acts12])
        rest_act = np.stack([rest.get((sj, a), rest[(sj, 'stand')]) for a in acts12])
        out[sj] = dict(mk=mk, fs=fs, es=es, acts11=acts11, acts12=acts12, si=si,
                       sm=sm, tpl=tpl_arr, rest_lie=rest_lie, rest_act=rest_act)
    return D, out


def file_decisions(ps, agg, tau, pa_key):
    """给每个窗口返回 action code (acts12 索引) 和 margin."""
    fs, es = ps['fs'], ps['es']
    sm = ps['sm']
    k = pa_key[2]
    pas = sm[pa_key]
    p12s = sm[('p12', k)]
    p11s = sm.get(('p11', k))
    codes = np.zeros(len(fs), dtype=int)
    margins = np.zeros(len(fs))
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        if agg == 'p12_mean':
            sc = p12s[ii].mean(0); o = np.argsort(sc)[::-1]
            margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        elif agg == 'p12_logmean':
            sc = np.log(np.clip(p12s[ii], 1e-9, 1)).mean(0); o = np.argsort(sc)[::-1]
            margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        elif agg == 'p12_paw':
            sc = (p12s[ii] * pas[ii, None]).sum(0)
            sc = sc / max(sc.sum(), 1e-9); o = np.argsort(sc)[::-1]
            margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        elif agg == 'p11_paw':
            # p11 类别顺序 = acts11, 映射回 acts12
            sc = (p11s[ii] * pas[ii, None]).sum(0)
            sc = sc / max(sc.sum(), 1e-9); o = np.argsort(sc)[::-1]
            margin = sc[o[0]] - sc[o[1]]
            pred = ps['acts12'].index(ps['acts11'][int(o[0])])
        elif agg == 'p12_hier':
            # 先选出动作类(排除 stand), 再与 stand 比
            sc = p12s[ii].mean(0).copy()
            sc[ps['si']] = sc[ps['si']]  # keep
            o = np.argsort(sc)[::-1]
            margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        else:
            raise ValueError(agg)
        if pred == ps['si'] or margin < tau:
            pred = ps['si']
        codes[ii] = pred; margins[ii] = margin
    return codes, margins


def build_P(ps, codes, alpha, rest_mode):
    rest_arr = ps['rest_lie'] if rest_mode == 'lie_only' else ps['rest_act']
    Pc = ps['tpl'][codes]
    Pr = rest_arr[codes]
    return alpha[:, None, None] * Pc + (1 - alpha)[:, None, None] * Pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='v4')
    ap.add_argument('--gates', default='v4,v6,mix')
    ap.add_argument('--ks', default='21')
    ap.add_argument('--pasmooth', default='box', choices=['box', 'gauss'])
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    ks = tuple(int(x) for x in args.ks.split(','))
    gates = args.gates.split(',')
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    for tag in args.tags.split(','):
        D_val, ps_val = prep_split(tag, 'val', rmap, REF, tpl_val, rest_val, gates, ks,
                                   pa_mode=args.pasmooth)
        D_te, ps_te = prep_split(tag, 'test', rmap, REF, tpl_te, rest_te, gates, ks,
                                 pa_mode=args.pasmooth)
        # 预计算真值数组 (sel5)
        def truth(D, recs_sp):
            f, e, s = D['f'], D['e'], D['s']
            sel5 = (e % 5 == 4)
            Ys = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
            Ms = np.stack([rmap[str(ff)]['label_mask'][int(ee)]
                           for ff, ee in zip(f[sel5], e[sel5])])
            return sel5, Ys.astype('float32'), Ms, s[sel5], f[sel5], e[sel5]
        sel5v, Yv, Mv, Sv, fv, ev = truth(D_val, val)
        sel5t, Yt, Mt, St, ft, et = truth(D_te, test)
        idx5v = np.flatnonzero(sel5v); idx5t = np.flatnonzero(sel5t)
        mapv = -np.ones(len(D_val['f']), dtype=int); mapv[idx5v] = np.arange(len(idx5v))
        mapt = -np.ones(len(D_te['f']), dtype=int); mapt[idx5t] = np.arange(len(idx5t))

        # 预计算每个 (agg, tau) 的 codes -> 加速
        t0 = time.time()
        aggs = ['p12_mean', 'p12_logmean', 'p12_paw', 'p11_paw'] \
            if ('p11_1' in D_val) else ['p12_mean', 'p12_logmean', 'p12_paw']
        cfg_list = list(itertools.product(
            gates, (21,), aggs,
            (0.0, 0.05, 0.1, 0.15, 0.2, 0.3),
            (0.01, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 0.7),
            ('lie_only', 'action')))
        val_res = {}
        # 预计算 codes_val per subject
        code_cache = {}
        for (pa_src, k, agg, tau, thr, rest_m) in cfg_list:
            pas_all = {}
            for sj, ps in ps_val.items():
                key = ('pa', pa_src, k)
                if key not in ps['sm']:
                    continue
                if (sj, pa_src, k, agg, tau) not in code_cache:
                    code_cache[(sj, pa_src, k, agg, tau)] = file_decisions(ps, agg, tau, key)[0]
                pas_all[sj] = ps['sm'][key]
            P_sel = np.zeros((len(Yv), 15, 2), dtype='float32')
            for sj, ps in ps_val.items():
                if sj not in pas_all:
                    continue
                mk = ps['mk']; sel_idx = mapv[mk]; valid = sel_idx >= 0
                codes = code_cache[(sj, pa_src, k, agg, tau)]
                alpha = (pas_all[sj] > thr).astype('float32')
                Pw = build_P(ps, codes, alpha, rest_m)
                P_sel[sel_idx[valid]] = Pw[valid]
            r = M.eval_combined(P_sel, Yv, Mv, Sv, REF)
            val_res[(pa_src, k, agg, tau, thr, rest_m)] = r
        order = sorted(val_res, key=lambda x: -val_res[x]['pck'])
        log('=== %s val 最优 15 (共 %d 配置, %.1fs) ===' % (tag, len(cfg_list), time.time() - t0))
        for cfg in order[:15]:
            r = val_res[cfg]
            log('  %-52s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
                str(cfg), r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
        best = order[0]
        log('%s val 最优: %s' % (tag, str(best)))
        # test 评估同一配置
        pa_src, k, agg, tau, thr, rest_m = best
        code_t = {}
        P_sel = np.zeros((len(Yt), 15, 2), dtype='float32')
        act_sel = np.zeros(len(Yt), dtype=bool)
        fn_sel = np.empty(len(Yt), object)
        for sj, ps in ps_te.items():
            key = ('pa', pa_src, k)
            codes, margins = file_decisions(ps, agg, tau, key)
            pas = ps['sm'][key]
            alpha = (pas > thr).astype('float32')
            Pw = build_P(ps, codes, alpha, rest_m)
            sel_idx = mapt[ps['mk']]; valid = sel_idx >= 0
            P_sel[sel_idx[valid]] = Pw[valid]
            act_sel[sel_idx[valid]] = (alpha > 0)[valid]
            names = np.where(codes == ps['si'], 'stand',
                             np.array(ps['acts12'], dtype=object)[codes])
            fn_sel[sel_idx[valid]] = names[valid]
        rt = M.eval_combined(P_sel, Yt, Mt, St, REF)
        fa = (fn_sel == D_te['y'][sel5t]).mean() if 'y' in D_te else float('nan')
        log('%s test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f' % (
            tag, rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3'], fa))
        yte = D_te['y'][sel5t]
        for subj in (1, 2, 3):
            m = St == subj
            rr = M.eval_combined(P_sel[m], Yt[m], Mt[m], St[m], REF)
            log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
        for a in sorted(set(yte.tolist())):
            m = yte == a
            rr = M.eval_combined(P_sel[m], Yt[m], Mt[m], St[m], REF)
            log('    %-22s n=%3d PCK %.3f angA %.1f facc %.2f' % (
                a, rr['n'], rr['pck'], rr['ang'], float((fn_sel[m] == a).mean())))
        # 保存
        # val 同配置重算并保存 (用于 λ 融合等)
        Pv_sel = np.zeros((len(Yv), 15, 2), dtype='float32')
        actv_sel = np.zeros(len(Yv), dtype=bool)
        fnv_sel = np.empty(len(Yv), object)
        for sj, ps in ps_val.items():
            key = ('pa', pa_src, k)
            codes, margins = file_decisions(ps, agg, tau, key)
            pas = ps['sm'][key]
            alpha = (pas > thr).astype('float32')
            Pw = build_P(ps, codes, alpha, rest_m)
            sel_idx = mapv[ps['mk']]; valid = sel_idx >= 0
            Pv_sel[sel_idx[valid]] = Pw[valid]
            actv_sel[sel_idx[valid]] = (alpha > 0)[valid]
            names = np.where(codes == ps['si'], 'stand',
                             np.array(ps['acts12'], dtype=object)[codes])
            fnv_sel[sel_idx[valid]] = names[valid]
        out_npz = args.out if args.out else 'setting1_%s_p12dec_preds.npz' % tag
        np.savez_compressed(osp.join(RES, out_npz),
                            P=P_sel, Y=Yt, M=Mt, S=St, f=ft, e=et,
                            y=yte, file_pred=fn_sel, active=act_sel,
                            P_val=Pv_sel, Y_val=Yv, M_val=Mv, S_val=Sv,
                            f_val=fv, e_val=ev, y_val=D_val['y'][sel5v],
                            file_pred_val=fnv_sel, active_val=actv_sel,
                            cfg=str(best))
    with open(osp.join(RES, 'setting1_v7_dec_%s.log' % args.tags.replace(',', '_')),
              'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
