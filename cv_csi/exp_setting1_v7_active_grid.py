"""v7 活跃头训练超参网格 (df_z 特征, train75->val16)."""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v7_active as A7      # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rest_feat = A7.rest_baseline_feats(train)
    variant = 'df_z'
    Xv, yv, fv, ev, sv, av, dv = A7.build_split(val, rest_feat, variant)
    Xt, yt, ft, et, st, at, dt = A7.build_split(train, rest_feat, variant)
    sel5 = (ev % 5 == 4)
    nf = np.array([y != 'stand' for y in yv])
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    # 先测 z 相关特征变体 (默认训练)
    for vv in ('z', 'df_z_eng', 'df_z_dr', 'zm', 'df_zm'):
        X2v, _, f2v, e2v, s2v, a2v, _ = A7.build_split(val, rest_feat, vv)
        X2t, _, _, _, s2t, a2t, _ = A7.build_split(train, rest_feat, vv)
        pa = np.zeros(len(X2v))
        for sj in (1, 2, 3):
            mtr = (s2t == sj); mva = (s2v == sj)
            if mva.sum() == 0 or mtr.sum() == 0:
                continue
            mu = X2t[mtr].mean(0); sd = np.maximum(X2t[mtr].std(0), 1e-6)
            Xtr = ((X2t[mtr] - mu) / sd).astype('float32')
            Xev = ((X2v[mva] - mu) / sd).astype('float32')
            clf = A7.fit_bce(Xtr, a2t[mtr].astype(int), seed=0, epochs=40)
            pa[mva] = A7.predict_prob(clf, Xev)
        pa_s = np.zeros_like(pa)
        for sj in (1, 2, 3):
            m = (s2v == sj)
            if m.sum():
                pa_s[m] = _smooth(pa[m], e2v[m], 21)
        s5 = (e2v % 5 == 4)
        nf2 = np.array([y != 'stand' for y in yv])
        log('feat %-16s D=%4d | AUROC raw %.4f s21 %.4f sel5 %.4f | 仅动作 %.4f | 文件级 %.4f' % (
            vv, X2t.shape[1], A7.auroc(pa, a2v), A7.auroc(pa_s, a2v),
            A7.auroc(pa_s[s5], a2v[s5]), A7.auroc(pa_s[nf2], a2v[nf2]),
            _file_auroc(pa_s, f2v, a2v)))
        del X2v, X2t
    configs = []
    for posw in (None, 2.0, 4.0):
        for sw_on in (False, True):
            base = dict(pos_weight=posw, sw=sw_on, epochs=40, hidden=(256, 64), dropout=0.3)
            configs.append(('posw%s_sw%d_e40' % (posw, sw_on), base))
    for ep in (80,):
        configs.append(('poswNone_sw0_e80', dict(pos_weight=None, sw=False, epochs=80,
                                                 hidden=(256, 64), dropout=0.3)))
        configs.append(('posw4_sw1_e80', dict(pos_weight=4.0, sw=True, epochs=80,
                                              hidden=(256, 64), dropout=0.3)))
    configs.append(('poswNone_sw0_e40_drop0.5', dict(pos_weight=None, sw=False, epochs=40,
                                                     hidden=(256, 64), dropout=0.5)))
    configs.append(('poswNone_sw0_e40_h512', dict(pos_weight=None, sw=False, epochs=40,
                                                  hidden=(512, 128), dropout=0.3)))
    for nm, cfg in configs:
        for seeds in ((0,), (0, 1, 2)):
            pa = np.zeros(len(Xv))
            for sj in (1, 2, 3):
                mtr = (st == sj); mva = (sv == sj)
                if mva.sum() == 0 or mtr.sum() == 0:
                    continue
                mu = Xt[mtr].mean(0); sd = np.maximum(Xt[mtr].std(0), 1e-6)
                Xtr = ((Xt[mtr] - mu) / sd).astype('float32')
                Xev = ((Xv[mva] - mu) / sd).astype('float32')
                sw = None
                if cfg['sw']:
                    # 每文件等总权重
                    ftr = ft[mtr]
                    cnt = {fh: (ftr == fh).sum() for fh in np.unique(ftr)}
                    w = np.array([1.0 / cnt[fh] for fh in ftr])
                    sw = w / w.mean()
                ps = []
                for s_ in seeds:
                    clf = A7.fit_bce(Xtr, at[mtr].astype(int), seed=s_, epochs=cfg['epochs'],
                                     hidden=cfg['hidden'], dropout=cfg['dropout'],
                                     pos_weight=cfg['pos_weight'], sw=sw)
                    ps.append(A7.predict_prob(clf, Xev))
                pa[mva] = np.mean(ps, 0)
            pa_s = np.zeros_like(pa)
            for sj in (1, 2, 3):
                m = (sv == sj)
                if m.sum():
                    pa_s[m] = _smooth(pa[m], ev[m], 21)
            log('%-28s seeds=%d | AUROC raw %.4f s21 %.4f sel5 %.4f | 仅动作 %.4f | 文件级 %.4f' % (
                nm, len(seeds), A7.auroc(pa, av), A7.auroc(pa_s, av),
                A7.auroc(pa_s[sel5], av[sel5]), A7.auroc(pa_s[nf], av[nf]),
                _file_auroc(pa_s, fv, av)))
    with open(osp.join(RES, 'setting1_v7_active_grid.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


def _smooth(pa, e, k):
    order = np.argsort(e)
    p = pa[order]
    n = len(p)
    half = k // 2
    cs = np.concatenate([[0.0], np.cumsum(p)])
    o = np.empty(n)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        o[i] = (cs[hi] - cs[lo]) / (hi - lo)
    res = np.empty_like(pa); res[order] = o
    return res


def _file_auroc(pa, f, act):
    fs = []; fl = []
    for fh in np.unique(f):
        m = (f == fh)
        fs.append(pa[m].mean()); fl.append(act[m].max())
    return A7.auroc(fs, fl)


if __name__ == '__main__':
    main()
