"""Setting 1 优化 v4b (方案第2步): 低置信度动作回退 + 软活跃门控 + 安全 rest 模板.

在 v4 (核心帧标签/模板 + 动作 rest 模板) 基础上, 针对误差分解暴露的两个问题:
    1) 活跃门控欠触发: pa 被稀疏核心帧标签训练后整体偏低 (截断 0.7 时很多文件只有 0~0.2 预测活跃)
       -> 软门控: alpha = clip((pa_s - lo)/(hi-lo), 0, 1), P = alpha*T_core + (1-alpha)*T_rest
    2) 文件级动作共识错误 (walk -> front_walk, left_lift -> right_lift, stand -> x):
       -> 低置信度回退: 文件级 p11 概率 top1-top2 边际 < tau 时, 整份文件按 stand/rest 输出;
       -> rest 模板安全模式: 只有预测动作为 lie 时才用它的 rest 模板 (镜像站姿), 其余用 stand rest.

所有配置在 val 选, test 只报告.
用法: python exp_setting1_v4b.py --stage scan
"""
import argparse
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


def precompute(D, tpl, rest, k):
    f, e, y, s = D['f'], D['e'], D['y'], D['s']
    n = len(f)
    pa_s = np.zeros(n); p11_s = None
    probs_mean = np.zeros(n)  # placeholder
    # per-window arrays: predicted action name for each agg, margin for each agg
    per_subj = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        fs, es = f[mk], e[mk]
        pa = D['pa_%d' % sj].astype('float64')
        p11 = D['p11_%d' % sj].astype('float64')
        acts11 = [str(a) for a in D['acts11_%d' % sj]]
        pas = V3.smooth_all(pa, fs, es, k)
        p11s = V3.smooth_all(p11, fs, es, k)
        # per-file aggregation
        files = np.unique(fs)
        fcls = {}; fmarg = {}
        for agg in ('prob_mean', 'log_mean', 'pa_weight'):
            cls_w = np.full(len(mk), -1, dtype=int)
            mar_w = np.zeros(len(mk))
            for fh in files:
                ii = np.flatnonzero(fs == fh)
                if agg == 'prob_mean':
                    pv = p11s[ii].mean(0)
                    sc = np.sort(pv)[::-1]
                    margin = sc[0] - sc[1]
                elif agg == 'log_mean':
                    lv = np.log(np.clip(p11s[ii], 1e-9, 1)).mean(0)
                    sc = np.sort(lv)[::-1]
                    margin = sc[0] - sc[1]
                else:
                    pv = (p11s[ii] * pas[ii, None]).sum(0)
                    pv = pv / max(pv.sum(), 1e-9)
                    sc = np.sort(pv)[::-1]
                    margin = sc[0] - sc[1]
                cls_w[ii] = int(sc.argmax()) if False else int(np.argmax(
                    pv if agg != 'log_mean' else lv))
                mar_w[ii] = margin
            fcls[agg] = cls_w; fmarg[agg] = mar_w
        per_subj[sj] = dict(mk=mk, acts11=acts11, pas=pas.astype('float32'),
                            p11s=p11s, fcls=fcls, fmarg=fmarg)
    return per_subj


def decode_b(D, per_subj, tpl, rest, rmap, REF, cfg):
    f, e, y, s = D['f'], D['e'], D['y'], D['s']
    n = len(f)
    P = np.zeros((n, 15, 2), dtype='float32')
    names = np.empty(n, dtype=object)
    file_names = np.empty(n, dtype=object)
    active = np.zeros(n, dtype=bool)
    for sj, ps in per_subj.items():
        mk = ps['mk']; acts11 = ps['acts11']
        pas = ps['pas']; cls_w = ps['fcls'][cfg['agg']]; mar = ps['fmarg'][cfg['agg']]
        stand_r = rest.get((sj, 'stand'), REF[sj])
        # fallback
        fb = mar < cfg['tau']
        cls_eff = np.where(fb, -1, cls_w)
        # active & soft alpha
        if cfg.get('soft', False):
            lo, hi = cfg['lo'], cfg['hi']
            alpha = np.clip((pas - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype('float32')
            if cfg.get('alpha_zero_below_thr', True):
                alpha[pas < cfg['thr']] = 0.0
        else:
            alpha = (pas > cfg['thr']).astype('float32')
        active[mk] = (alpha > 0).astype(bool)
        # core / rest templates per window
        Pc = np.repeat(stand_r[None], len(mk), 0)
        Pr = np.repeat(stand_r[None], len(mk), 0)
        for c, an in enumerate(acts11):
            sel = (cls_eff == c)
            if not sel.any():
                continue
            Pc[sel] = tpl.get((sj, an), stand_r)
            if cfg['rest'] == 'action':
                Pr[sel] = rest.get((sj, an), stand_r)
            elif cfg['rest'] == 'lie_only' and an == 'lie':
                Pr[sel] = rest.get((sj, an), stand_r)
            else:
                Pr[sel] = stand_r
            file_names[mk[sel]] = an
        file_names[mk[cls_eff < 0]] = 'stand'
        Pw = alpha[:, None, None] * Pc + (1 - alpha)[:, None, None] * Pr
        P[mk] = Pw
        names[mk] = np.where(alpha > 0, np.array(['stand'] * len(mk), dtype=object), 'stand')
    sel5 = (e % 5 == 4)
    Ys = np.stack([rmap[ff]['kps'][int(ee)] for ff, ee in zip(f, e)])
    Ms = np.stack([rmap[ff]['label_mask'][int(ee)] for ff, ee in zip(f, e)])
    r = M.eval_combined(P[sel5], Ys[sel5].astype('float32'), Ms[sel5], s[sel5], REF)
    actv = D['actv'].astype(int)
    r['aacc'] = float((active[sel5] == actv[sel5]).mean())
    r['facc'] = float((file_names[sel5] == y[sel5]).mean())
    return r, P, sel5, Ys, Ms, f, e, s, y, file_names, active


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='scan', choices=['scan'])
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
    D_val = V3.load_probs(osp.join(RES, 'setting1_v4_val_probs.npz'))
    D_te = V3.load_probs(osp.join(RES, 'setting1_v4_test_probs.npz'))
    PC_val = {}
    for k in (1, 5, 9, 15, 21):
        PC_val[k] = precompute(D_val, tpl_val, rest_val, k)
    PC_te = {}
    for k in (1, 5, 9, 15, 21):
        PC_te[k] = precompute(D_te, tpl_te, rest_te, k)
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    # margin 分布 (val/test 每个文件的 agg=prob_mean k9)
    for tag, PC in (('val', PC_val), ('test', PC_te)):
        mar = PC[9][1]['fmarg']['prob_mean']
        log('%s file prob margin: min %.3f q10 %.3f median %.3f max %.3f' % (
            tag, mar.min(), np.quantile(mar, .1), np.median(mar), mar.max()))

    configs = []
    # 硬门控 + tau 网格
    for agg in ('prob_mean', 'log_mean', 'pa_weight'):
        for k in (1, 5, 9, 15, 21):
            for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
                for tau in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
                    for rest_m in ('lie_only', 'action'):
                        configs.append(('hard_%s_k%d_t%.1f_tau%.2f_%s' % (
                            agg, k, thr, tau, rest_m),
                            dict(agg=agg, k=k, thr=thr, tau=tau, rest=rest_m, soft=False)))
    # 软门控
    for agg in ('prob_mean', 'pa_weight'):
        for k in (5, 9, 15):
            for tau in (0.0, 0.1, 0.2):
                for (lo, hi) in ((0.1, 0.5), (0.2, 0.6), (0.3, 0.7)):
                    configs.append(('soft_%s_k%d_tau%.2f_%.1f_%.1f' % (
                        agg, k, tau, lo, hi),
                        dict(agg=agg, k=k, thr=0.0, lo=lo, hi=hi, tau=tau,
                             rest='lie_only', soft=True)))

    log('=== v4b val 配置扫描 (%d 配置) ===' % len(configs))
    val_res = {}
    for nm, cfg in configs:
        r, *_ = decode_b(D_val, PC_val[cfg['k']], tpl_val, rest_val, rmap, REF, cfg)
        val_res[nm] = (r, cfg)
    order = sorted(val_res, key=lambda x: -val_res[x][0]['pck'])
    for nm in order[:25]:
        r = val_res[nm][0]
        p = r['pck']
        print('  %-42s PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f facc %.3f' % (
            nm, p, r['mpjpe'], r['ang'], r['e1'], r['e3'], r['facc']))
    best_nm = order[0]
    best_r, best_cfg = val_res[best_nm]
    log('val 最优: %s (PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f facc %.3f)' % (
        best_nm, best_r['pck'], best_r['mpjpe'], best_r['ang'], best_r['e1'], best_r['e3'],
        best_r['facc']))
    log('')
    log('=== v4b test 评估 (同一 val 最优配置) ===')
    (r_te, P_te, sel5_te, Ys_te, Ms_te, f_te, e_te, s_te, y_te, fn_te, act_te) = decode_b(
        D_te, PC_te[best_cfg['k']], tpl_te, rest_te, rmap, REF, best_cfg)
    log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
        r_te['pck'], r_te['mpjpe'], r_te['ang'], r_te['ang_all'], r_te['e1'], r_te['e3'],
        r_te['facc'], r_te['aacc']))
    log('  对照 v4 (file_pa_weight k9 t0.7): PCK 0.8714 MPJPE 0.0229 angA 19.16 angAll 8.69 E1 0.627 E3 0.504')
    for subj in (1, 2, 3):
        m = s_te[sel5_te] == subj
        rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                             s_te[sel5_te][m], REF)
        log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
            subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
    log('  逐动作:')
    for a in sorted(set(y_te[sel5_te].tolist())):
        m = y_te[sel5_te] == a
        rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                             s_te[sel5_te][m], REF)
        log('    %-22s n=%3d PCK %.3f angA %.1f facc %.2f aacc %.2f' % (
            a, rr['n'], rr['pck'], rr['ang'],
            float((fn_te[sel5_te][m] == y_te[sel5_te][m]).mean()),
            float((act_te[sel5_te][m] == D_te['actv'].astype(int)[sel5_te][m]).mean())))
    np.savez_compressed(osp.join(RES, 'setting1_v4b_preds.npz'),
                        P=P_te[sel5_te], Y=Ys_te[sel5_te], M=Ms_te[sel5_te],
                        S=s_te[sel5_te], f=f_te[sel5_te], e=e_te[sel5_te],
                        y=y_te[sel5_te], file_pred=fn_te[sel5_te],
                        active=act_te[sel5_te].astype(int), cfg=best_nm)
    with open(osp.join(RES, 'setting1_v4b_scan.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
