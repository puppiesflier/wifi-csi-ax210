"""Setting 1 v7 特征筛选 (活跃检测 AUROC): 对比 v4 基线 / v6 delta / 相对站姿基线 / 上下文 / 能量特征.

协议: train75 训练, val16 评估 (只选特征, 不看 test).
用法: python exp_setting1_v7_active.py [--variants a,b,c]
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


# ---------------------------------------------------------------- feature builder
def window_base(amp, stride=1):
    """返回 (n, 576) [mean, std, absdiff] 和窗口末帧 idx."""
    n = len(amp)
    F = []
    es = []
    for st in range(0, n - 20 + 1, stride):
        seg = amp[st:st + 20]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
        es.append(st + 19)
    return np.stack(F).astype('float32'), np.array(es)


def feat_blocks(r, rest_feat, variant):
    """单个文件的特征: 返回 (X [nw, D], es)."""
    amp = np.abs(r['csi']).astype('float32')
    n = len(amp)
    F, es = window_base(amp)
    parts = [F]
    med = np.median(F, axis=0)
    if 'df' in variant:  # file median delta (v6)
        parts.append(F - med[None])
    if 'dr' in variant:  # subject rest baseline delta
        parts.append(F - rest_feat[r['subject']][None])
    if 'z' in variant:  # 文件内 robust z-score (per dim)
        sd = np.maximum(np.median(np.abs(F - med[None]), axis=0) * 1.4826, 1e-3)
        parts.append(np.clip((F - med[None]) / sd[None], -10, 10))
    if 'zm' in variant:  # 文件内 mean/std z-score
        sd2 = np.maximum(F.std(0), 1e-3)
        parts.append(np.clip((F - F.mean(0)[None]) / sd2[None], -10, 10))
    if 'half' in variant:  # signed half-window diff
        H = []
        for st in range(0, n - 20 + 1):
            seg = amp[st:st + 20]
            H.append((seg[:10].mean(0) - seg[10:].mean(0)).astype('float32'))
        parts.append(np.stack(H))
    if 'ctx' in variant:  # 40-frame context mean/std (相对当前窗)
        C = []
        for st in range(0, n - 20 + 1):
            lo = max(0, st - 10); hi = min(n, st + 30)
            big = amp[lo:hi]
            C.append(np.concatenate([big.mean(0) - F[len(C)][:192],
                                     big.std(0) - F[len(C)][192:384]]))
        parts.append(np.stack(C).astype('float32'))
    if 'eng' in variant:  # 标量能量特征
        dif = np.abs(np.diff(amp, axis=0)).mean(1)
        dif = np.concatenate([[dif[0]], dif])
        k = 5
        cs = np.concatenate([[0.0], np.cumsum(dif)])
        sm = np.array([(cs[min(n, i + k // 2 + 1)] - cs[max(0, i - k // 2)]) /
                       (min(n, i + k // 2 + 1) - max(0, i - k // 2)) for i in range(n)])
        E = []
        for st, e in zip(range(0, n - 20 + 1), es):
            seg = amp[st:st + 20]
            ad = np.abs(np.diff(seg, axis=0)).mean(1)
            m = seg.mean(1)
            E.append([sm[e], ad.mean(), ad.std(), m.std(),
                      float(np.linalg.norm(seg.mean(0) - rest_feat[r['subject']][:192]))])
        E = np.array(E, dtype='float32')
        # 文件内归一化运动能量 / 相对受试者静息能量
        en = (E[:, :1] - np.quantile(E[:, :1], .1)) / max(
            np.quantile(E[:, :1], .9) - np.quantile(E[:, :1], .1), 1e-6)
        parts.append(np.concatenate([E, en], 1))
    return np.concatenate(parts, 1).astype('float32'), es


def build_split(recs, rest_feat, variant):
    X, y, f, e_idx, subj, actv, dev = [], [], [], [], [], [], []
    for r in recs:
        Xf, es = feat_blocks(r, rest_feat, variant)
        cm = V4.core_mask(r['kps'], M.REF[r['subject']], r['action'])
        dv = np.linalg.norm(r['kps'] - M.REF[r['subject']], axis=-1).max(1)
        for i, e in enumerate(es):
            X.append(Xf[i]); y.append(r['action']); f.append(r['file'])
            e_idx.append(e); subj.append(r['subject'])
            actv.append(bool(cm[e])); dev.append(float(dv[e]))
    return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
            np.array(subj), np.array(actv), np.array(dev))


def rest_baseline_feats(train_recs):
    """受试者站立基线 (训练集 stand 文件窗口特征均值) 576 维."""
    out = {}
    for sj in (1, 2, 3):
        Fs = []
        for r in train_recs:
            if r['subject'] == sj and r['action'] == 'stand':
                F, _ = window_base(np.abs(r['csi']).astype('float32'))
                Fs.append(F.mean(0))
        out[sj] = np.stack(Fs).mean(0).astype('float32')
    return out


# ---------------------------------------------------------------- training
def fit_bce(Xtr, ytr, seed=0, epochs=40, hidden=(256, 64), dropout=0.3,
            pos_weight=None, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]
    layers = []
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, 1)]
    clf = nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr.astype('float32'))
    pw = None if pos_weight is None else torch.tensor(float(pos_weight))
    swt = None if sw is None else torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logit = clf(Xt[b]).squeeze(1)
            if swt is None:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logit, yt[b], pos_weight=pw)
            else:
                l = nn.functional.binary_cross_entropy_with_logits(
                    logit, yt[b], pos_weight=pw, reduction='none')
                loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict_prob(clf, X):
    with torch.no_grad():
        return torch.sigmoid(clf(torch.from_numpy(X)).squeeze(1)).numpy()


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='base,df,dr,df_dr,df_half,df_ctx,df_eng,'
                                          'df_dr_half,df_z,df_dr_half_ctx_eng')
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rest_feat = rest_baseline_feats(train)
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    for variant in args.variants.split(','):
        Xv, yv, fv, ev, sv, av, dv = build_split(val, rest_feat, variant)
        Xt, yt, ft, et, st, at, dt = build_split(train, rest_feat, variant)
        pa = np.zeros(len(Xv))
        for sj in (1, 2, 3):
            mtr = (st == sj); mva = (sv == sj)
            if mva.sum() == 0 or mtr.sum() == 0:
                continue
            mu = Xt[mtr].mean(0); sd = np.maximum(Xt[mtr].std(0), 1e-6)
            Xtr = ((Xt[mtr] - mu) / sd).astype('float32')
            Xev = ((Xv[mva] - mu) / sd).astype('float32')
            clf = fit_bce(Xtr, at[mtr].astype(int), seed=0, epochs=40)
            pa[mva] = predict_prob(clf, Xev)
        # 平滑
        from exp_setting1_v3 import smooth_all
        pa_s = np.zeros_like(pa)
        for sj in (1, 2, 3):
            m = (sv == sj)
            if m.sum():
                pa_s[m] = smooth_all(pa[m], fv[m], ev[m], 21)
        sel5 = (ev % 5 == 4)
        nf = np.array([y != 'stand' for y in yv])
        log('%-22s D=%4d | AUROC raw %.4f s21 %.4f sel5 %.4f | 仅动作文件 %.4f | 文件级 %.4f' % (
            variant, Xt.shape[1], auroc(pa, av), auroc(pa_s, av), auroc(pa_s[sel5], av[sel5]),
            auroc(pa_s[nf], av[nf]),
            _file_auroc(pa_s, fv, av)))
        # per action within-file AUROC (平滑后)
        for a in sorted(set(yv.tolist())):
            m = (yv == a)
            if av[m].sum() in (0, m.sum()):
                continue
            log('      %-20s pos %.2f AUROC %.3f' % (a, av[m].mean(), auroc(pa_s[m], av[m])))
        np.save(osp.join(RES, 'v7_active_val_%s.npy' % variant), pa.astype('float32'))
    with open(osp.join(RES, 'setting1_v7_active_feat.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


def _file_auroc(pa, f, act):
    fs = []; fl = []
    for fh in np.unique(f):
        m = (f == fh)
        fs.append(pa[m].mean()); fl.append(act[m].max())
    return auroc(fs, fl)


if __name__ == '__main__':
    main()
