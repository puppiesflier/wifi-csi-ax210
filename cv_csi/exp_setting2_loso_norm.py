"""Setting 2 (LOSO 跨人) 概率训练 - subject-invariant 归一化变体.

与 exp_setting2_loso_probs.py 相同训练流程 (pooled p12 + 活跃头, 3 折, 3 seeds),
但归一化不再用 per-subject stand 统计 (已验证会将目标特征压向 stand), 改为两种
不依赖受试者统计的归一化:
    g  (global source z-score): 用 2 个源受试者全部窗口的池化 mean/std 标准化,
       源与目标都用同一套统计 (目标不需要任何标定数据);
    f  (per-file robust z): 每个文件内按列求 median / MAD (1.4826*MAD, 下限 1e-3),
       z = clip((F - med) / sd, -10, 10); 源与目标对每个文件独立做, 无需任何统计量,
       天然去掉文件/人的静态偏移与尺度.
产物:
    results/setting2_loso_{g,f}_fold{t}.npz
    results/setting2_loso_norm_models_fold{t}.pt  (g/f 各 3 p12 + 3 act state_dict, 及 g 的统计)
日志: results/setting2_loso_norm.log
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402
from exp_setting2_loso_probs import (feats_file, fit_ce, fit_bce, predict_p12, predict_pa,
                                     auroc, NEW, RES, CLASSES)  # noqa: E402


def robust_z_file(F):
    med = np.median(F, 0)
    sd = np.maximum(np.median(np.abs(F - med), 0) * 1.4826, 1e-3)
    return np.clip((F - med) / sd, -10, 10).astype('float32')


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    print('computing features for %d files...' % len(recs), flush=True)
    B20, ACT, ES = {}, {}, {}
    for r in recs:
        b, a, es = feats_file(r)
        B20[r['file']] = b; ACT[r['file']] = a; ES[r['file']] = es
    print('features done', flush=True)
    c2i = {a: i for i, a in enumerate(CLASSES)}
    log = []

    def lg(x=''):
        print(x, flush=True); log.append(x)

    for t in (1, 2, 3):
        src = [r for r in recs if r['subject'] != t]
        tgt = [r for r in recs if r['subject'] == t]
        out = {}
        f_all = np.concatenate([np.full(len(ES[r['file']]), r['file'], dtype=object) for r in tgt])
        e_all = np.concatenate([ES[r['file']] for r in tgt])
        s_all = np.concatenate([np.full(len(ES[r['file']]), r['subject']) for r in tgt])
        y_all = np.concatenate([np.full(len(ES[r['file']]), r['action'], dtype=object) for r in tgt])
        core_all = []
        for r in tgt:
            cm = V4.core_mask(r['kps'], REF[t], r['action'])
            core_all.append(cm[ES[r['file']]].astype('float32'))
        core_all = np.concatenate(core_all)
        out.update(f=f_all, e=e_all, s=s_all, y=y_all, acts12=np.array(CLASSES))
        saved = {}

        for nm in ('g', 'f'):
            if nm == 'g':
                # 源池化全局统计
                b_src = np.concatenate([B20[r['file']] for r in src], 0)
                a_src = np.concatenate([ACT[r['file']] for r in src], 0)
                st = dict(mu_b=b_src.mean(0), sd_b=np.maximum(b_src.std(0), 1e-6),
                          mu_a=a_src.mean(0), sd_a=np.maximum(a_src.std(0), 1e-6))
                nrm = lambda D, key, r_: ((D[r_['file']] - st['mu_' + key]).astype('float32') /
                                          st['sd_' + key].astype('float32'))
            else:
                st = None
                nrm = lambda D, key, r_: robust_z_file(D[r_['file']])
            # ---- 训练 p12 ----
            Xs, ys = [], []
            for r in src:
                Xs.append(nrm(B20, 'b', r))
                ys.append(np.full(len(ES[r['file']]), c2i[r['action']]))
            Xtr = np.concatenate(Xs); ytr = np.concatenate(ys)
            ccnt = np.bincount(ytr, minlength=len(CLASSES)).astype('float64')
            sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
            p12_clfs = [fit_ce(Xtr, ytr, len(CLASSES), sw, seed=s, epochs=40) for s in (0, 1, 2)]
            # ---- 训练 active ----
            Xs, ys, fs = [], [], []
            for r in src:
                Xs.append(nrm(ACT, 'a', r))
                cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
                ys.append(cm[ES[r['file']]].astype('float32'))
                fs.append(np.full(len(ES[r['file']]), r['file'], dtype=object))
            Xtr2 = np.concatenate(Xs); ytr2 = np.concatenate(ys); ftr = np.concatenate(fs)
            cnt = {fh: int((ftr == fh).sum()) for fh in np.unique(ftr)}
            sw2 = np.array([1.0 / cnt[fh] for fh in ftr], dtype='float32'); sw2 /= sw2.mean()
            act_clfs = [fit_bce(Xtr2, ytr2, sw2, seed=s, epochs=40) for s in (0, 1, 2)]
            # ---- 目标预测 ----
            Xb = np.concatenate([nrm(B20, 'b', r) for r in tgt], 0)
            Xa = np.concatenate([nrm(ACT, 'a', r) for r in tgt], 0)
            p12 = predict_p12(p12_clfs, Xb).astype('float32')
            pa = predict_pa(act_clfs, Xa).astype('float32')
            out['p12_' + nm] = p12; out['pa_' + nm] = pa
            ok = []
            for fh in np.unique(f_all):
                ii = np.flatnonzero(f_all == fh)
                gt = str(y_all[ii[0]])
                if gt == 'stand':
                    continue
                ps = ACV.smooth_box(p12[ii], 21)
                ok.append(str(CLASSES[int(ps.mean(0).argmax())]) == gt)
            pa_s = np.empty_like(pa)
            for fh in np.unique(f_all):
                ii = np.flatnonzero(f_all == fh)
                pa_s[ii] = ACV.smooth_box(pa[ii][:, None], 21)[:, 0]
            au = auroc(pa_s, core_all)
            lg('fold%d %s | 目标动作文件 acc %.3f | 活跃 AUROC %.4f | mean pa %.3f' % (
                t, nm, np.mean(ok), au, float(pa.mean())))
            saved[nm] = dict(p12=[c.state_dict() for c in p12_clfs],
                             act=[c.state_dict() for c in act_clfs], st=st)
        np.savez_compressed(osp.join(RES, 'setting2_loso_norm_fold%d.npz' % t), **out)
        torch.save(saved, osp.join(RES, 'setting2_loso_norm_models_fold%d.pt' % t))
        lg('fold%d saved' % t)
    with open(osp.join(RES, 'setting2_loso_norm.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
