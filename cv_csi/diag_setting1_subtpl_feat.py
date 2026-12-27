"""Setting 1 v10 子模板自动选择: CSI 特征最近质心 (feat_nn) / 软加权 (feat_soft), val 上界与真实配置.

对照 (val, 单平均模板, oracle 动作+活跃): PCK 0.9140 E1 0.643 E3 0.476
      (K=2 oracle选 0.9235 / K=3 0.9295 / K=4 0.9304; reg_nn K=2 0.9131 无增益)
本脚本: 用窗口特征 (base20, 受试者内标准化) 选子模板, 不依赖回归/真值姿态.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402
import diag_setting1_subtpl_oracle as SUB  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))

    # 特征
    Ftr = {}
    for r in train:
        F, es = ACV.feats_file(r)
        Ftr[r['file']] = F['base20'].astype('float32')
    Fva = {}
    for r in val:
        F, es = ACV.feats_file(r)
        Fva[r['file']] = F['base20'].astype('float32')
    stats = {}
    for sj in (1, 2, 3):
        X = np.concatenate([Ftr[r['file']] for r in train if r['subject'] == sj], 0)
        stats[sj] = (X.mean(0), np.maximum(X.std(0), 1e-6))

    D = np.load(osp.join(RES, 'setting1_v9_val_probs.npz'), allow_pickle=True)
    f, e, s, y, core = D['f'], D['e'], D['s'], D['y'], D['core']
    sel5 = (e % 5 == 4)
    Yv = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])]).astype('float32')
    Mv = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
    Sv = s[sel5]; yv = y[sel5]
    pa_s = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        pa_s[sj] = V3.smooth_all(D['pa_%d' % sj].astype('float64'), f[mk], e[mk], 21)
    z9 = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)

    for K in (2, 3, 4):
        sub = SUB.build_sub(train, REF, K, tpl_val)
        # 特征质心
        fcent = {}
        for sj in (1, 2, 3):
            mu, sd = stats[sj]
            for a in sorted(set(r['action'] for r in train if r['subject'] == sj)):
                cents, mdevs = sub[(sj, a)]
                kk = len(cents)
                feats = [[] for _ in range(kk)]
                for r in train:
                    if r['subject'] != sj or r['action'] != a or a == 'stand':
                        continue
                    cm = V4.core_mask(r['kps'], REF[sj], a)
                    es = np.arange(19, len(r['kps']))
                    Xf = (Ftr[r['file']] - mu) / sd
                    for i, ei in enumerate(es):
                        if cm[ei]:
                            j = int(((r['kps'][ei][None] - cents) ** 2).sum((-1, -2)).argmin())
                            feats[j].append(Xf[i])
                fc = np.stack([np.stack(v).mean(0) if v else np.zeros(576, dtype='float32')
                               for v in feats])
                fcent[(sj, a)] = fc
        for mode in ('feat_nn', 'feat_soft'):
            for sig in ((0.0,) if mode == 'feat_nn' else (0.5, 1.0, 2.0, 4.0)):
                P_or = np.zeros((len(Yv), 15, 2), dtype='float32')
                P_real = np.zeros_like(P_or)
                for j, gi in enumerate(np.flatnonzero(sel5)):
                    sj = int(s[gi]); ff, ee = f[gi], e[gi]
                    a = str(y[gi])
                    if (sj, a) not in sub:
                        continue
                    cents, mdevs = sub[(sj, a)]
                    mu, sd = stats[sj]
                    x = (Fva[str(ff)][int(ee) - 19] - mu) / sd
                    if (sj, a) in fcent:
                        fc = fcent[(sj, a)]
                        d = ((fc - x[None]) ** 2).sum(1)
                        if mode == 'feat_nn':
                            w = np.zeros(len(cents), dtype='float32'); w[int(d.argmin())] = 1.0
                        else:
                            w = np.exp(-d / (2 * sig * sig * fc.shape[1]))
                            w = (w / w.sum()).astype('float32')
                    else:
                        w = np.ones(len(cents), dtype='float32') / len(cents)
                    tpl_w = (w[:, None, None] * cents).sum(0)
                    act_ok = bool(core[gi]) if a != 'stand' else False
                    if act_ok:
                        P_or[j] = tpl_w
                    else:
                        P_or[j] = rest_val.get((sj, a), rest_val.get((sj, 'stand'), REF[sj]))
                    pa_v = pa_s[sj][np.flatnonzero((f[np.flatnonzero(s == sj)] == ff) &
                                                   (e[np.flatnonzero(s == sj)] == ee))[0]]
                    act_p = str(z9['file_pred_val'][j])
                    if pa_v > 0.7 and (sj, act_p) in sub:
                        cp, mp = sub[(sj, act_p)]
                        if (sj, act_p) in fcent:
                            fcp = fcent[(sj, act_p)]
                            dp = ((fcp - x[None]) ** 2).sum(1)
                            if mode == 'feat_nn':
                                wp = np.zeros(len(cp), dtype='float32'); wp[int(dp.argmin())] = 1.0
                            else:
                                wp = np.exp(-dp / (2 * sig * sig * fcp.shape[1]))
                                wp = (wp / wp.sum()).astype('float32')
                        else:
                            wp = np.ones(len(cp), dtype='float32') / len(cp)
                        P_real[j] = (wp[:, None, None] * cp).sum(0)
                    else:
                        P_real[j] = rest_val.get((sj, act_p), rest_val.get((sj, 'stand'), REF[sj]))
                r_or = M.eval_combined(P_or, Yv, Mv, Sv, REF)
                r_re = M.eval_combined(P_real, Yv, Mv, Sv, REF)
                print('K=%d %-9s sig=%.1f | oracle门控 PCK %.4f E1 %.3f E3 %.3f | 真实门控 PCK %.4f E1 %.3f E3 %.3f' % (
                    K, mode, sig, r_or['pck'], r_or['e1'], r_or['e3'],
                    r_re['pck'], r_re['e1'], r_re['e3']), flush=True)


if __name__ == '__main__':
    main()
