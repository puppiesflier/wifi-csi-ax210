"""Setting 1 优化 v2: 会话级(文件内)归一化特征 + 上下文特征 + 集成/共享分类器。

在 exp_setting1_template.py (PCK 0.8362 / 融合 0.8462) 基础上尝试提高活跃检测与 11 类分类:
    1) 特征: 原始 amp 统计(mean/std/absdiff) 对比 文件内逐子载波 z-score 归一化 (消除每次采集的基线差异:
       实测同受试者不同文件间 mean-amp std 15.5 > 文件内时间 std 10.8)
    2) 上下文: 增加 40 帧大窗统计, 半窗(前10/后10)均值
    3) 分类器: 多种子集成 / 跨受试者共享(带受试者 one-hot)
用法:
    python exp_setting1_v2.py --stage feat      # 特征对比 (train75 -> val16)
    python exp_setting1_v2.py --stage full      # 选定特征后 train+val91 -> test
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402
import exp_setting1_template as M     # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


# ------------------------------------------------------------------ features
def file_window_feats(amp, st, variant):
    """amp: (T,192) 已按需归一化; st: 窗口起点 (20 帧)."""
    seg = amp[st:st + 20]
    parts = [seg.mean(0), seg.std(0), np.abs(np.diff(seg, axis=0)).mean(0)]
    if 'ext' in variant:
        parts += [seg[:10].mean(0), seg[10:].mean(0)]
    if 'ctx' in variant:
        lo = max(0, st - 10); hi = min(len(amp), st + 30)
        big = amp[lo:hi]
        parts += [big.mean(0), big.std(0)]
    return np.concatenate(parts).astype('float32')


def build_feats(recs, refs, variant='z', stride=1):
    X, y, f, e_idx, subj, actv = [], [], [], [], [], []
    for r in recs:
        amp = np.abs(r['csi']).astype('float32')          # (T,192)
        n = len(amp)
        z = None
        if 'z' in variant:
            med = np.median(amp, axis=0)
            sd = amp.std(axis=0)
            z = (amp - med) / np.maximum(sd, 1e-3)
        src = z if ('z' in variant and 'raw' not in variant) else amp
        if variant == 'zraw':
            src = z
        af = M.active_flag(r['kps'], refs[r['subject']])
        for st in range(0, n - 20 + 1, stride):
            fv = file_window_feats(src, st, variant)
            if variant == 'zraw':
                fv = np.concatenate([fv, file_window_feats(amp, st, 'raw')])
            X.append(fv)
            y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
            subj.append(r['subject']); actv.append(bool(af[st + 19]))
    return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
            np.array(subj), np.array(actv))


# ------------------------------------------------------------------ models
def fit_mlp(Xtr, ytr, n_cls, seed=0, epochs=40, hidden=(256, 64), dropout=0.3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    layers = []
    d = Xtr.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, n_cls)]
    clf = nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(clf(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict_prob(clf, X):
    with torch.no_grad():
        return torch.softmax(clf(torch.from_numpy(X)), 1).numpy()


def make_templates(tr_recs, subj, REF):
    acts_all = sorted(set(r['action'] for r in tr_recs if r['subject'] == subj))
    ref_sub = REF[subj]
    tpl = {}
    for a in acts_all:
        ks = []
        for r in tr_recs:
            if r['subject'] != subj or r['action'] != a:
                continue
            s_ = M.active_flag(r['kps'], ref_sub)
            ks.append(r['kps'][s_].mean(0) if s_.sum() >= 5 else r['kps'].mean(0))
        tpl[a] = np.stack(ks).mean(0) if ks else ref_sub
    return tpl, acts_all


def train_per_subject(tr_recs, subj, FEAT, REF, seeds=(0, 1, 2), hidden=(256, 64),
                      dropout=0.3, epochs=40):
    X, y, f, e, s, actv = FEAT
    sel = (s == subj)
    Xs, ys, asv = X[sel], y[sel], actv[sel]
    acts = sorted(set(ys.tolist()))
    a2i = {a: i for i, a in enumerate(acts)}
    yi = np.array([a2i[a] for a in ys])
    mu = Xs.mean(0); sd = np.maximum(Xs.std(0), 1e-6)
    Xn = (Xs - mu) / sd
    acts11 = [a for a in acts if a != 'stand']
    m11 = np.array([a in acts11 for a in ys])
    a2i11 = {a: i for i, a in enumerate(acts11)}
    y11 = np.array([a2i11[a] for a in ys[m11]])
    c12 = [fit_mlp(Xn, yi, len(acts), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    ca = [fit_mlp(Xn, asv.astype(int), 2, seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
          for sd_ in seeds]
    c11 = [fit_mlp(Xn[m11], y11, len(acts11), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    tpl, _ = make_templates(tr_recs, subj, REF)
    return dict(kind='per_subject', clf12=c12, clfa=ca, clf11=c11, acts=acts,
                acts11=acts11, a2i=a2i, mu=mu, sd=sd, tpl=tpl, ref_sub=REF[subj])


def train_shared(tr_recs, FEAT, REF, seeds=(0, 1, 2), hidden=(256, 64), dropout=0.3,
                 epochs=40, subj_list=(1, 2, 3)):
    X, y, f, e, s, actv = FEAT
    acts = sorted(set(y.tolist()))
    a2i = {a: i for i, a in enumerate(acts)}
    yi = np.array([a2i[a] for a in y])
    # 特征标准化用全局 train 统计 + 受试者 one-hot
    mu = X.mean(0); sd = np.maximum(X.std(0), 1e-6)
    Xs = (X - mu) / sd
    oh = np.zeros((len(X), len(subj_list)), dtype='float32')
    for j, sj in enumerate(subj_list):
        oh[:, j] = (s == sj).astype('float32')
    Xn = np.concatenate([Xs, oh], 1).astype('float32')
    acts11 = [a for a in acts if a != 'stand']
    m11 = np.array([a in acts11 for a in y])
    a2i11 = {a: i for i, a in enumerate(acts11)}
    y11 = np.array([a2i11[a] for a in y[m11]])
    c12 = [fit_mlp(Xn, yi, len(acts), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    ca = [fit_mlp(Xn, actv.astype(int), 2, seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
          for sd_ in seeds]
    c11 = [fit_mlp(Xn[m11], y11, len(acts11), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    tpl = {sj: make_templates(tr_recs, sj, REF)[0] for sj in subj_list}
    return dict(kind='shared', clf12=c12, clfa=ca, clf11=c11, acts=acts,
                acts11=acts11, a2i=a2i, mu=mu, sd=sd, tpl=tpl,
                subj_list=subj_list, ref_sub=REF)


def predict_model(model, X, subj, out_dim):
    """返回 (p12, pa, p11) 概率 (多种子平均; shared 支持 one-hot)."""
    if model['kind'] == 'shared':
        Xs = (X - model['mu']) / model['sd']
        oh = np.zeros((len(X), len(model['subj_list'])), dtype='float32')
        for j, sj in enumerate(model['subj_list']):
            oh[:, j] = (subj == sj).astype('float32')
        Xn = np.concatenate([Xs, oh], 1).astype('float32')
    else:
        Xn = (X - model['mu']) / model['sd']
    p12 = np.mean([predict_prob(c, Xn) for c in model['clf12']], 0)
    pa = np.mean([predict_prob(c, Xn) for c in model['clfa']], 0)[:, 1]
    p11 = np.mean([predict_prob(c, Xn) for c in model['clf11']], 0)
    return p12, pa, p11


def decode(model, subj, f, e, p12, pa, p11, k_smooth, thr, soft=False):
    tpl = model['tpl'][subj] if model['kind'] == 'shared' else model['tpl']
    meta = dict(acts=model['acts'], acts11=model['acts11'], tpl=tpl)
    return M.decode_hier(meta, f, e, p12, pa, p11, k_smooth=k_smooth, thr=thr, soft=soft)


def eval_split(models, FEAT_split, rmap, refs, k_smooth, thr, soft=False, subjs=(1, 2, 3)):
    X, y, f, e, s, actv = FEAT_split
    Ps, Ys, Ms, Ss, aaccs, accs11 = [], [], [], [], [], []
    for subj in subjs:
        msk = (s == subj)
        if msk.sum() == 0:
            continue
        Xv, yv, fv, ev, sv, av = X[msk], y[msk], f[msk], e[msk], s[msk], actv[msk]
        p12, pa, p11 = predict_model(models[subj], Xv, sv, None)
        outP, pred_act, cls11, p12s, pas, pred_names = decode(
            models[subj], subj, fv, ev, p12, pa, p11, k_smooth, thr, soft)
        sel5 = (ev % 5 == 4)
        Ms_ = np.stack([rmap[fv[i]]['label_mask'][ev[i]] for i in range(len(yv))])
        Ys_ = np.stack([rmap[fv[i]]['kps'][ev[i]] for i in range(len(yv))])
        Ps.append(outP[sel5]); Ys.append(Ys_[sel5]); Ms.append(Ms_[sel5]); Ss.append(sv[sel5])
        aaccs.append((pred_act[sel5] == av.astype(int)[sel5]).mean())
        sel11 = sel5 & (yv != 'stand')
        if sel11.any():
            accs11.append((pred_names[sel11] == yv[sel11]).mean())
    P = np.concatenate(Ps); Y = np.concatenate(Ys); M_ = np.concatenate(Ms); S = np.concatenate(Ss)
    r = M.eval_combined(P, Y, M_, S, refs)
    r['aacc'] = float(np.mean(aaccs))
    r['acc11'] = float(np.mean(accs11)) if accs11 else float('nan')
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='feat', choices=['feat', 'full'])
    ap.add_argument('--variants', default='raw,z,z_ext,z_ctx,zraw')
    ap.add_argument('--out', default=r'D:\WiFi-CSI\results\setting1_v2.log')
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'
    M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs)
    M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    tr_files = set(r['file'] for r in train)
    va_files = set(r['file'] for r in val)
    te_files = set(r['file'] for r in test)

    lines = []

    def log(s=''):
        print(s); lines.append(s)

    def subset(FEAT, files):
        X, y, f, e, s, a = FEAT
        m = np.array([fi in files for fi in f])
        return (X[m], y[m], f[m], e[m], s[m], a[m])

    for variant in args.variants.split(','):
        log('=== variant %s ===' % variant)
        FEAT = build_feats(recs, REF, variant=variant, stride=1)
        log('  X dim = %d' % FEAT[0].shape[1])
        FEAT_TR = subset(FEAT, tr_files); FEAT_VA = subset(FEAT, va_files)
        models = {}
        for subj in (1, 2, 3):
            models[subj] = train_per_subject(train, subj, FEAT_TR, REF, seeds=(0,), hidden=(256, 64))
        for k, thr in [(5, 0.5), (21, 0.6)]:
            r = eval_split(models, FEAT_VA, rmap, REF, k, thr)
            log('  [%s train75] k=%2d thr=%.1f  PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f aacc %.3f acc11 %.3f' % (
                variant, k, thr, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'],
                r['aacc'], r['acc11']))
        del FEAT

    with open(args.out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('->', args.out)


if __name__ == '__main__':
    main()
