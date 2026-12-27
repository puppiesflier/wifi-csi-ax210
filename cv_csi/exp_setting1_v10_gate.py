"""Setting 1 v10 门控优化: 活跃门控(alpha) 是 val 上的主要瓶颈.

依据 diag_setting1_oracle.py:
    A 当前 v9         val PCK 0.8954 E1 0.323 E3 0.326
    B oracle动作      val PCK 0.8920 E1 0.323 E3 0.324   (分类器误判不是主瓶颈)
    C oracle动作+活跃 val PCK 0.9140 E1 0.643 E3 0.476   (门控是主瓶颈)

本脚本:
1. 验证能重建 v9 的 P (与 setting1_v9_p12dec_preds.npz 逐元素一致);
2. 门控源 AUROC (v4/v6/v7/v8/mix) 在 val/test 的活跃检测 (vs core_mask);
3. 阈值扫描: alpha = pa_s > thr, 阈值/thr 在 val 选, test 报告;
4. 按动作分位数门控: 每动作目标活跃占比 q_a 由训练文件 core 比例给出,
   文件内 alpha = pa_s >= quantile(pa_s, 1-q_a) (top-q_a 段, 可选连续段).
   不依赖任何测试标签; q_a 只用训练文件统计.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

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


def load_probs(name):
    z = np.load(osp.join(RES, name), allow_pickle=True)
    return {k: z[k] for k in z.files}


def box_smooth(prob, f, e, k):
    return V3.smooth_all(prob, f, e, k)


def build_ctx(split, recs, REF, rmap, tpl, rest):
    """返回该 split 的全窗口解码上下文 (每受试者)."""
    D9 = load_probs('setting1_v9_%s_probs.npz' % split)
    D6 = load_probs('setting1_v6_%s_probs.npz' % split)
    D8 = load_probs('setting1_v8_%s_probs.npz' % split)
    D7 = load_probs('setting1_v7_%s_probs.npz' % split)
    D4 = load_probs('setting1_v4_%s_probs.npz' % split)
    f, e, s, y = D9['f'], D9['e'], D9['s'], D9['y']
    ctx = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        acts12 = [str(x) for x in D9['acts12_%d' % sj]]
        si = acts12.index('stand')
        p12 = D9['p12_%d' % sj].astype('float64')
        p12s = box_smooth(p12, fs, es, 21)
        # 门控源 (box k=21 平滑)
        gates = {}
        gates['v4'] = box_smooth(D4['pa_%d' % sj].astype('float64'), fs, es, 21)
        gates['v6'] = box_smooth(D6['pa_%d' % sj].astype('float64'), fs, es, 21)
        gates['v8'] = box_smooth(D8['pa_%d' % sj].astype('float64'), fs, es, 21)
        if ('pa_%d' % sj) in D7:
            gates['v7'] = box_smooth(D7['pa_%d' % sj].astype('float64'), fs, es, 21)
        gates['v6v8'] = 0.5 * gates['v6'] + 0.5 * gates['v8']
        # 模板表 (与 v7_dec 相同)
        tpl_arr = np.stack([rest[(sj, 'stand')] if a == 'stand'
                            else tpl.get((sj, a), rest[(sj, 'stand')]) for a in acts12])
        rest_arr = np.stack([rest.get((sj, a), rest[(sj, 'stand')]) for a in acts12])
        ctx[sj] = dict(mk=mk, fs=fs, es=es, acts12=acts12, si=si,
                       p12s=p12s, gates=gates, tpl=tpl_arr, rest=rest_arr)
    return D9, ctx


def file_codes(ps, tau):
    """v9 文件级共识 codes (p12_mean, margin<tau -> stand)."""
    fs = ps['fs']; p12s = ps['p12s']
    codes = np.zeros(len(fs), dtype=int)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        sc = p12s[ii].mean(0); o = np.argsort(sc)[::-1]
        margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
        if margin < tau:
            pred = ps['si']
        codes[ii] = pred
    return codes


def eval_split(D, ctx, rmap, REF, alpha_fn, codes_tau=0.15):
    """按 alpha_fn(ps, fs_file, e, code, pa) -> alpha (n,) 生成 P 并评估 sel5."""
    f, e, s, y = D['f'], D['e'], D['s'], D['y']
    sel5 = (e % 5 == 4)
    Ys = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])]).astype('float32')
    Ms = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
    Ss = s[sel5]; ys = y[sel5]
    P = np.zeros((len(Ys), 15, 2), dtype='float32')
    map5 = -np.ones(len(f), dtype=int)
    map5[np.flatnonzero(sel5)] = np.arange(int(sel5.sum()))
    for sj, ps in ctx.items():
        codes = file_codes(ps, codes_tau)
        alpha = alpha_fn(ps, codes)
        Pw = alpha[:, None, None] * ps['tpl'][codes] + (1 - alpha)[:, None, None] * ps['rest'][codes]
        m5 = map5[ps['mk']]; valid = m5 >= 0
        P[m5[valid]] = Pw[valid]
    r = M.eval_combined(P, Ys, Ms, Ss, REF)
    return r, P, Ys, Ms, Ss, ys, sel5


def core_fracs(tr_recs, REF):
    """每 (受试者, 动作) 训练文件的平均核心帧占比."""
    out = {}
    for sj in (1, 2, 3):
        for a in sorted(set(r['action'] for r in tr_recs if r['subject'] == sj)):
            fr = []
            for r in tr_recs:
                if r['subject'] != sj or r['action'] != a:
                    continue
                if a == 'stand':
                    fr.append(0.0)
                else:
                    cm = V4.core_mask(r['kps'], REF[sj], a)
                    fr.append(float(cm.mean()))
            if fr:
                out[(sj, a)] = float(np.mean(fr))
    return out


def quantile_gate(ps, codes, qmap, mode='topq'):
    fs = ps['fs']; es = ps['es']; pa = ps['gates']['v6']
    alpha = np.zeros(len(fs), dtype='float32')
    acts12 = ps['acts12']
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        ii = ii[np.argsort(es[ii])]
        code = int(codes[ii[0]])
        a = acts12[code]
        if a == 'stand':
            continue
        q = qmap.get(a, 0.0)
        if q <= 0:
            continue
        n = len(ii)
        nact = max(1, int(round(q * n)))
        p = pa[ii]
        if mode == 'topq':
            thr = np.sort(p)[::-1][min(nact - 1, n - 1)]
            alpha[ii] = (p >= thr - 1e-9).astype('float32')
        elif mode == 'contig':
            # 取 pa 峰值附近连续 nact 帧
            pk = int(np.argmax(p))
            lo = max(0, min(pk - nact // 2, n - nact))
            sel = np.zeros(n, dtype=bool); sel[lo:lo + nact] = True
            alpha[ii] = sel.astype('float32')
        elif mode == 'topq_smooth':
            # 阈值 = 文件内分位数, 再用连续段兜底: 选 >= thr 的最大连续段
            thr = np.sort(p)[::-1][min(nact - 1, n - 1)]
            m = p >= thr - 1e-9
            # 取包含峰值的最长连续段
            idx = np.flatnonzero(m)
            best = []
            if len(idx):
                splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                best = max(splits, key=len)
            sel = np.zeros(n, dtype=bool); sel[best] = True
            alpha[ii] = sel.astype('float32')
    return alpha


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    torch_threads = 1
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)

    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    Dv, ctxv = build_ctx('val', recs, REF, rmap, tpl_val, rest_val)
    Dt, ctxt = build_ctx('test', recs, REF, rmap, tpl_te, rest_te)
    log = []

    def lg(x=''):
        print(x); log.append(x)

    # 1. 验证重建 v9 路径
    rv, Pv, Yv, Mv, Sv, yv, sel5v = eval_split(
        Dv, ctxv, rmap, REF, lambda ps, c: (ps['gates']['v6'] > 0.7).astype('float32'))
    rt, Pt, Yt, Mt, St, yt, sel5t = eval_split(
        Dt, ctxt, rmap, REF, lambda ps, c: (ps['gates']['v6'] > 0.7).astype('float32'))
    z9v = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)
    dv = np.abs(Pv - z9v['P_val']).max(); dt = np.abs(Pt - z9v['P']).max()
    lg('重建 v9 路径: val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f | maxdiff val %.2g test %.2g'
       % (rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3'], dv, dt))

    # 2. 门控源 AUROC (sel5 窗口, vs truth core)
    lg('\n=== 门控源 AUROC (sel5, vs core_mask) ===')
    for split, D, ctx, sel5 in (('val', Dv, ctxv, sel5v), ('test', Dt, ctxt, sel5t)):
        f, e, s = D['f'], D['e'], D['s']
        truth = np.zeros(len(f), dtype=bool)
        for i in range(len(f)):
            r = rmap[str(f[i])]
            if r['action'] == 'stand':
                continue
            cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
            truth[i] = cm[int(e[i])]
        row = []
        for nm in ('v4', 'v6', 'v7', 'v8', 'v6v8'):
            if nm not in ctx[1]['gates']:
                continue
            sc = np.zeros(len(f)); ok = np.zeros(len(f), bool)
            for sj, ps in ctx.items():
                sc[ps['mk']] = ps['gates'][nm]; ok[ps['mk']] = True
            row.append('%s %.4f' % (nm, auroc(sc[sel5 & ok], truth[sel5 & ok])))
        lg('  %s: %s' % (split, ' | '.join(row)))

    # 3. 阈值扫描 (gate=v6, 固定)
    lg('\n=== 阈值扫描 (gate=v6, box21) ===')
    lg('  thr   | val PCK  E1    E3    | test PCK  E1    E3')
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rv, *_ = eval_split(Dv, ctxv, rmap, REF,
                            lambda ps, c, thr=thr: (ps['gates']['v6'] > thr).astype('float32'))
        rt, *_ = eval_split(Dt, ctxt, rmap, REF,
                            lambda ps, c, thr=thr: (ps['gates']['v6'] > thr).astype('float32'))
        lg('  %.2f  | %.4f %.3f %.3f | %.4f %.3f %.3f' % (
            thr, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))

    # 3b. 其他门控源 (thr=0.7)
    lg('\n=== 门控源对比 (thr=0.7, box21) ===')
    for nm in ('v4', 'v6', 'v7', 'v8', 'v6v8'):
        if nm not in ctxv[1]['gates']:
            continue
        rv, *_ = eval_split(Dv, ctxv, rmap, REF,
                            lambda ps, c, nm=nm: (ps['gates'][nm] > 0.7).astype('float32'))
        rt, *_ = eval_split(Dt, ctxt, rmap, REF,
                            lambda ps, c, nm=nm: (ps['gates'][nm] > 0.7).astype('float32'))
        lg('  %-5s | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            nm, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))

    # 4. 按动作分位数门控 (q_a 来自训练文件 core 占比; 每受试者各自 q)
    qv = core_fracs(train, REF)
    qte = core_fracs(train + val, REF)
    lg('\n=== 按动作分位数门控 (v6, 每受试者 q_a 来自训练文件 core 占比) ===')
    for mode in ('topq', 'contig', 'topq_smooth'):
        res = {}
        for split, D, ctx, qall in (('val', Dv, ctxv, qv), ('test', Dt, ctxt, qte)):
            sel5 = (D['e'] % 5 == 4)
            Ys = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(D['f'][sel5], D['e'][sel5])]).astype('float32')
            Ms = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(D['f'][sel5], D['e'][sel5])])
            Ss = D['s'][sel5]
            P = np.zeros((len(Ys), 15, 2), dtype='float32')
            map5 = -np.ones(len(D['f']), dtype=int)
            map5[np.flatnonzero(sel5)] = np.arange(int(sel5.sum()))
            for sj, ps in ctx.items():
                codes = file_codes(ps, 0.15)
                qmap = {a: qall.get((sj, a), 0.0) for a in ps['acts12']}
                alpha = quantile_gate(ps, codes, qmap, mode)
                Pw = alpha[:, None, None] * ps['tpl'][codes] + (1 - alpha)[:, None, None] * ps['rest'][codes]
                m5 = map5[ps['mk']]; valid = m5 >= 0
                P[m5[valid]] = Pw[valid]
            res[split] = M.eval_combined(P, Ys, Ms, Ss, REF)
        lg('  %-12s | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            mode, res['val']['pck'], res['val']['e1'], res['val']['e3'],
            res['test']['pck'], res['test']['e1'], res['test']['e3']))

    # 5. 逐文件门控诊断 (用真值动作, 只比较 pred gate vs oracle core gate)
    lg('\n=== 逐文件门控诊断 (真值动作; pred=v6 pa>0.7 vs oracle core_mask) ===')
    for split, D, ctx in (('val', Dv, ctxv), ('test', Dt, ctxt)):
        lg('--- %s ---' % split)
        for sj, ps in ctx.items():
            fs, es = ps['fs'], ps['es']
            pa = ps['gates']['v6']
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                r = rmap[str(fh)]
                a = r['action']
                cm = V4.core_mask(r['kps'], REF[sj], a)
                core = cm[es[ii]].astype('float32')
                alpha = (pa[ii] > 0.7).astype('float32')
                if a == 'stand':
                    continue
                ai = ps['acts12'].index(a) if a in ps['acts12'] else ps['si']
                tpl_p = ps['tpl'][ai]; rest_p = ps['rest'][ai]
                Pp = alpha[:, None, None] * tpl_p + (1 - alpha)[:, None, None] * rest_p
                Po = core[:, None, None] * tpl_p + (1 - core)[:, None, None] * rest_p
                Yf = np.stack([rmap[str(fh)]['kps'][int(ee)] for ee in es[ii]]).astype('float32')
                Mf = np.stack([rmap[str(fh)]['label_mask'][int(ee)] for ee in es[ii]])
                Sf = np.full(len(ii), sj)
                rp = M.eval_combined(Pp, Yf, Mf, Sf, REF)
                ro = M.eval_combined(Po, Yf, Mf, Sf, REF)
                inter = float((alpha * core).sum()); uni = float(((alpha + core) > 0).sum())
                lg('  %-24s %-20s trueq %.2f predq %.2f IoU %.2f | pred PCK %.3f E1 %.3f E3 %.3f | oracle PCK %.3f E1 %.3f E3 %.3f' % (
                    fh, a, core.mean(), alpha.mean(), inter / max(uni, 1),
                    rp['pck'], rp['e1'], rp['e3'], ro['pck'], ro['e1'], ro['e3']))

    # 6. 新门控方法 (val 选, test 报)
    lg('\n=== 新门控方法 (v6 pa) ===')

    def vit_alpha(ps, pen):
        fs, es = ps['fs'], ps['es']
        pa = np.clip(ps['gates']['v6'], 1e-6, 1 - 1e-6)
        alpha = np.zeros(len(fs), dtype='float32')
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh); ii = ii[np.argsort(es[ii])]
            alpha[ii] = V3.viterbi_bin(pa[ii], pen).astype('float32')
        return alpha

    def hyst_alpha(ps, hi, lo):
        fs, es = ps['fs'], ps['es']
        pa = ps['gates']['v6']
        alpha = np.zeros(len(fs), dtype='float32')
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh); ii = ii[np.argsort(es[ii])]
            p = pa[ii]; on = False
            for j in range(len(p)):
                if not on and p[j] > hi:
                    on = True
                elif on and p[j] < lo:
                    on = False
                alpha[ii[j]] = 1.0 if on else 0.0
        return alpha

    def soft_alpha(ps, lo, hi):
        pa = ps['gates']['v6']
        return np.clip((pa - lo) / max(hi - lo, 1e-6), 0, 1).astype('float32')

    def p12_alpha(ps, codes, thr, w):
        """alpha = (1-w)*pa + w*(1-p12[stand]) 阈值."""
        si = ps['si']
        p_nonstand = 1.0 - ps['p12s'][:, si]
        sc = (1 - w) * ps['gates']['v6'] + w * p_nonstand
        return (sc > thr).astype('float32')

    # 6a viterbi
    for pen in (0.5, 1.0, 2.0, 4.0, 8.0):
        rv, *_ = eval_split(Dv, ctxv, rmap, REF, lambda ps, c, pen=pen: vit_alpha(ps, pen))
        rt, *_ = eval_split(Dt, ctxt, rmap, REF, lambda ps, c, pen=pen: vit_alpha(ps, pen))
        lg('  viterbi pen=%.1f | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            pen, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
    # 6b hysteresis
    for hi, lo in ((0.7, 0.3), (0.7, 0.5), (0.8, 0.4), (0.8, 0.5), (0.6, 0.4)):
        rv, *_ = eval_split(Dv, ctxv, rmap, REF, lambda ps, c, hi=hi, lo=lo: hyst_alpha(ps, hi, lo))
        rt, *_ = eval_split(Dt, ctxt, rmap, REF, lambda ps, c, hi=hi, lo=lo: hyst_alpha(ps, hi, lo))
        lg('  hyst hi=%.1f lo=%.1f | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            hi, lo, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
    # 6c soft alpha
    for lo, hi in ((0.4, 0.9), (0.5, 0.9), (0.6, 0.9), (0.5, 0.8), (0.3, 0.8)):
        rv, *_ = eval_split(Dv, ctxv, rmap, REF, lambda ps, c, lo=lo, hi=hi: soft_alpha(ps, lo, hi))
        rt, *_ = eval_split(Dt, ctxt, rmap, REF, lambda ps, c, lo=lo, hi=hi: soft_alpha(ps, lo, hi))
        lg('  soft lo=%.1f hi=%.1f | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
            lo, hi, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
    # 6d p12-based gate
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        for thr in (0.5, 0.6, 0.7, 0.8):
            rv, *_ = eval_split(Dv, ctxv, rmap, REF,
                                lambda ps, c, w=w, thr=thr: p12_alpha(ps, c, thr, w))
            rt, *_ = eval_split(Dt, ctxt, rmap, REF,
                                lambda ps, c, w=w, thr=thr: p12_alpha(ps, c, thr, w))
            lg('  p12mix w=%.1f thr=%.1f | val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
                w, thr, rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))

    with open(osp.join(RES, 'setting1_v10_gate.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
