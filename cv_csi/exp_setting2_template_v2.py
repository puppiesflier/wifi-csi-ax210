"""Setting 2 (LOSO 跨人) 主路线 v2: 分类/活跃头少样本微调 + subject-invariant 归一化.

三种输入归一化:
    c1 : 原 per-subject stand-refit (setting2_loso_fold{t}.npz / models_fold{t}.pt)
    g  : 源池化全局 z-score (setting2_loso_norm_fold{t}.npz 的 p12_g/pa_g)
    f  : 每文件内 robust z (med/MAD, clip ±10) (p12_f/pa_f)
每种归一化下评估:
    frozen : 跨人头冻结 + 跨人模板 (无目标标签; c1 即原 C1, g/f 为新基线)
    C2b    : 1 stand + 1 动作文件 (轮换 11 动作; 12 次) -> 微调 p12/活跃头 + 个人模板
    C3     : 每动作 1 次 (12 文件, 3 轮换) -> 微调 p12/活跃头 + 全部个人模板
    C4     : 每动作 2 次 (24 文件, 3 轮换) -> 同上 K=2
微调: 在原 3-seed MLP 权重上以 lr=3e-4, 25 epoch 再训练 (类均衡 CE / 文件均衡 BCE),
      预测取 3 seed softmax/sigmoid 平均; 解码沿用 box k=21, τ=0.15, gate thr=0.70.
日志: results/setting2_template_v2.log  结果: results/setting2_template_v2.json
"""
import json
import os.path as osp
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting2_template_eval as TE  # noqa: E402
from exp_setting2_loso_probs import (feats_file, predict_p12, predict_pa, NEW, RES,
                                     CLASSES)  # noqa: E402
from exp_setting2_loso_norm import robust_z_file  # noqa: E402


def mlp(d_in, out, hidden=(256, 64), dropout=0.3):
    layers = []; d = d_in
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, out)]
    return torch.nn.Sequential(*layers)


def ft_p12(states, X, y, epochs=25, lr=3e-4, batch=64):
    Xt = torch.from_numpy(X.astype('float32')); yt = torch.from_numpy(y.astype('int64'))
    ccnt = np.bincount(y, minlength=len(CLASSES)).astype('float64')
    sw = (1.0 / np.maximum(ccnt[y], 1.0)).astype('float32'); sw /= sw.mean()
    swt = torch.from_numpy(sw)
    clfs = []
    for si, sd in enumerate(states):
        torch.manual_seed(si)
        clf = mlp(X.shape[1], len(CLASSES)); clf.load_state_dict(sd)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
        n = len(Xt)
        for _ in range(epochs):
            clf.train(); perm = torch.randperm(n)
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                l = F.cross_entropy(clf(Xt[b]), yt[b], reduction='none')
                loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
                opt.zero_grad(); loss.backward(); opt.step()
        clf.eval(); clfs.append(clf)
    return clfs


def ft_act(states, X, y, sw, epochs=25, lr=3e-4, batch=64):
    Xt = torch.from_numpy(X.astype('float32'))
    yt = torch.from_numpy(y.astype('float32')); swt = torch.from_numpy(sw.astype('float32'))
    clfs = []
    for si, sd in enumerate(states):
        torch.manual_seed(si)
        clf = mlp(X.shape[1], 1); clf.load_state_dict(sd)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
        n = len(Xt)
        for _ in range(epochs):
            clf.train(); perm = torch.randperm(n)
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                logit = clf(Xt[b]).squeeze(1)
                l = F.binary_cross_entropy_with_logits(logit, yt[b], reduction='none')
                loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
                opt.zero_grad(); loss.backward(); opt.step()
        clf.eval(); clfs.append(clf)
    return clfs


def build_tpl(cal_recs, t, REF, cross_tpl, cross_rest):
    tp, rp = TE.tpl_from_files(cal_recs, REF[t])
    tpl, rest = TE.fill_fallback(tp, rp, cross_tpl, cross_rest)
    stand_pose = tpl.get('stand')
    if stand_pose is None:
        stand_pose = cross_tpl['stand']
    for x in CLASSES:
        if x == 'lie':
            rest[x] = rp['lie'] if rp.get('lie') is not None else cross_rest['lie']
        else:
            rest[x] = stand_pose
    return tpl, rest


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    print('computing features...', flush=True)
    B20, ACT, ES = {}, {}, {}
    for r in recs:
        b, a, es = feats_file(r)
        B20[r['file']] = b; ACT[r['file']] = a; ES[r['file']] = es
    print('features done', flush=True)
    log = []
    summary = {}

    def lg(x=''):
        print(x, flush=True); log.append(x)

    for t in (1, 2, 3):
        src = [r for r in recs if r['subject'] != t]
        tgt = [r for r in recs if r['subject'] == t]
        tgt_files = sorted(set(r['file'] for r in tgt))
        by_rep = {}
        for r in tgt:
            rep = int(re.search(r'(\d)\.npz$', r['file']).group(1))
            by_rep[(r['action'], rep)] = r['file']
        stand_files = sorted([r['file'] for r in tgt if r['action'] == 'stand'])

        z_old = {k: v for k, v in np.load(osp.join(RES, 'setting2_loso_fold%d.npz' % t),
                                          allow_pickle=True).items()}
        zn = {k: v for k, v in np.load(osp.join(RES, 'setting2_loso_norm_fold%d.npz' % t),
                                       allow_pickle=True).items()}
        m_old = torch.load(osp.join(RES, 'setting2_loso_models_fold%d.pt' % t),
                           map_location='cpu', weights_only=False)
        m_new = torch.load(osp.join(RES, 'setting2_loso_norm_models_fold%d.pt' % t),
                           map_location='cpu', weights_only=False)

        # 跨人模板
        tpls, rests = [], []
        for sj in sorted(set(r['subject'] for r in src)):
            rs = [r for r in src if r['subject'] == sj]
            tp, rest_p = TE.tpl_from_files(rs, REF[sj])
            tpls.append(tp); rests.append(rest_p)
        cross_tpl, cross_rest = TE.merge_cross(tpls, rests)
        for a in CLASSES:
            if cross_tpl[a] is None:
                cross_tpl[a] = cross_rest.get('stand') or REF[t]
            if cross_rest[a] is None:
                cross_rest[a] = cross_rest.get('stand') or REF[t]

        # 每种归一化的目标特征矩阵 + 冻结头状态
        fmat, astat = {}, {}
        for nm in ('c1', 'g', 'f'):
            Xb, Xa = {}, {}
            for r in tgt:
                fh = r['file']
                if nm == 'c1':
                    mub, sdb = m_old['st_b_stand'][t]; mua, sda = m_old['st_a_stand'][t]
                    Xb[fh] = ((B20[fh] - mub) / sdb).astype('float32')
                    Xa[fh] = ((ACT[fh] - mua) / sda).astype('float32')
                elif nm == 'g':
                    st = m_new['g']['st']
                    Xb[fh] = ((B20[fh] - st['mu_b']) / st['sd_b']).astype('float32')
                    Xa[fh] = ((ACT[fh] - st['mu_a']) / st['sd_a']).astype('float32')
                else:
                    Xb[fh] = robust_z_file(B20[fh]); Xa[fh] = robust_z_file(ACT[fh])
            fmat[nm] = (Xb, Xa)
            if nm == 'c1':
                astat[nm] = (m_old['p12'], m_old['act'])
            else:
                astat[nm] = (m_new[nm]['p12'], m_new[nm]['act'])
        core = {r['file']: V4.core_mask(r['kps'], REF[t], r['action'])[ES[r['file']]].astype('float32')
                for r in tgt}
        lg('\n================ Fold %d (目标受试者 %d) ================' % (t, t))
        fold_res = {}

        for nm, zz in (('c1', z_old), ('g', zn), ('f', zn)):
            pk, ak = ('p12_c1', 'pa_c1') if nm == 'c1' else ('p12_' + nm, 'pa_' + nm)
            # 冻结基线
            zft = {k: v for k, v in zz.items()}
            zft['p12_ft'] = zz[pk]; zft['pa_ft'] = zz[ak]
            P, codes, alpha, pas = TE.decode(zft, cross_tpl, cross_rest, 'p12_ft', 'pa_ft')
            r = TE.evaluate(zz, P, codes, pas, rmap, REF)
            fold_res[nm + '_frozen'] = r
            lg(TE.fmt(nm + ' frozen', r))

            def run_ft(cal_files, eval_files, tag):
                Xb, Xa = fmat[nm]
                p12_states, act_states = astat[nm]
                Xc = np.concatenate([Xb[x] for x in cal_files], 0)
                yc = np.concatenate([np.full(len(Xb[x]), CLASSES.index(rmap[x]['action']))
                                     for x in cal_files])
                clfs = ft_p12(p12_states, Xc, yc)
                p12_new = predict_p12(clfs, np.concatenate([Xb[x] for x in tgt_files], 0))
                Xc2 = np.concatenate([Xa[x] for x in cal_files], 0)
                yc2 = np.concatenate([core[x] for x in cal_files], 0)
                cnt = {x: len(core[x]) for x in cal_files}
                sw2 = np.concatenate([np.full(cnt[x], 1.0 / cnt[x], dtype='float32')
                                      for x in cal_files])
                sw2 /= sw2.mean()
                aclfs = ft_act(act_states, Xc2, yc2, sw2)
                pa_new = predict_pa(aclfs, np.concatenate([Xa[x] for x in tgt_files], 0))
                z2 = dict(zz)
                z2['p12_ft'] = p12_new.astype('float32'); z2['pa_ft'] = pa_new.astype('float32')
                cal_recs = [rmap[x] for x in cal_files]
                tpl, rest = build_tpl(cal_recs, t, REF, cross_tpl, cross_rest)
                P, codes, alpha, pas = TE.decode(z2, tpl, rest, 'p12_ft', 'pa_ft')
                r = TE.evaluate(z2, P, codes, pas, rmap, REF, files_keep=set(eval_files))
                lg(TE.fmt('%s %s' % (nm, tag), r))
                return r

            # ---- C2b: 1 stand + 1 动作 (轮换 11 动作) ----
            sf_cal = stand_files[0]
            rs = []
            for a in [x for x in CLASSES if x != 'stand']:
                af = sorted([r['file'] for r in tgt if r['action'] == a])[0]
                cal = [sf_cal, af]
                ev = [x for x in tgt_files if x not in set(cal)]
                rs.append(run_ft(cal, ev, 'C2b(%s)' % a))
            agg = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
            fold_res[nm + '_C2b'] = agg
            lg(TE.fmt(nm + ' C2b 均值(11动作)', agg))

            # ---- C3 / C4: 每动作 1 / 2 次, 3 轮换 ----
            for K in (1, 2):
                rot = []
                for r_eval in (1, 2, 3):
                    reps = [1, 2, 3]
                    if K == 1:
                        cal_reps = [r_eval]; ev_reps = [q for q in reps if q != r_eval]
                    else:
                        cal_reps = [q for q in reps if q != r_eval]; ev_reps = [r_eval]
                    cal = [by_rep[(a, q)] for a in CLASSES for q in cal_reps if (a, q) in by_rep]
                    ev = [by_rep[(a, q)] for a in CLASSES for q in ev_reps if (a, q) in by_rep]
                    rot.append(run_ft(cal, ev, 'C%d rot%d' % (2 + K, r_eval)))
                agg = {k: float(np.mean([x[k] for x in rot])) for k in rot[0]}
                fold_res['%s_C%d' % (nm, 2 + K)] = agg
                lg(TE.fmt('%s C%d 均值' % (nm, 2 + K), agg))
        summary['fold%d' % t] = fold_res

    lg('\n================ 三折均值 (mean ± std) ================')
    keys = ['%s_%s' % (nm, c) for nm in ('c1', 'g', 'f')
            for c in ('frozen', 'C2b', 'C3', 'C4')]
    for k in keys:
        vals = [summary['fold%d' % t][k] for t in (1, 2, 3)]
        lg('%-10s PCK %.4f±%.4f MPE %.4f±%.4f angA %5.1f±%.1f angAll %5.1f±%.1f E1 %.3f±%.3f E3 %.3f±%.3f facc %.3f±%.3f AUROC %.3f±%.3f' % (
            k,
            np.mean([v['pck'] for v in vals]), np.std([v['pck'] for v in vals]),
            np.mean([v['mpjpe'] for v in vals]), np.std([v['mpjpe'] for v in vals]),
            np.mean([v['ang'] for v in vals]), np.std([v['ang'] for v in vals]),
            np.mean([v['ang_all'] for v in vals]), np.std([v['ang_all'] for v in vals]),
            np.mean([v['e1'] for v in vals]), np.std([v['e1'] for v in vals]),
            np.mean([v['e3'] for v in vals]), np.std([v['e3'] for v in vals]),
            np.mean([v['facc'] for v in vals]), np.std([v['facc'] for v in vals]),
            np.mean([v['auroc'] for v in vals]), np.std([v['auroc'] for v in vals])))
    with open(osp.join(RES, 'setting2_template_v2.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    with open(osp.join(RES, 'setting2_template_v2.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
