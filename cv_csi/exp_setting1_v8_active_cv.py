"""v8 活跃头特征 3 折文件实例 CV (train+val 91 文件, 不含 test).

目的: v7 特征 df_z 是在 val16 上选的, 但 val 不含 left_lift / walk / front_walk;
用覆盖 12 类动作的 3 折实例 CV 比较特征变体的跨实例泛化 (重点 left_lift / walk).
"""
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


def smooth_gauss(prob, fs, es, k=31):
    sigma = max(k / 4.0, 1e-6); half = k // 2
    xs = np.arange(-half, half + 1); w = np.exp(-0.5 * (xs / sigma) ** 2)
    out = np.empty_like(prob)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh); oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); o = np.empty_like(p)
        for i in range(n):
            lo = max(0, i - half); hi = min(n, i + half + 1)
            ww = w[lo - i + half:hi - i + half]
            o[i] = (p[lo:hi] * ww).sum() / ww.sum()
        out[oo] = o
    return out


def file_blocks(r):
    amp = np.abs(r['csi']).astype('float32')
    n = len(amp)
    es = np.arange(19, n)
    F = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    base = np.stack(F).astype('float32')
    med = np.median(base, 0)
    sd = np.maximum(np.median(np.abs(base - med), 0) * 1.4826, 1e-3)
    z = np.clip((base - med) / sd, -10, 10).astype('float32')
    df = (base - med).astype('float32')
    # 文件内逐维秩 (0~1)
    order = np.argsort(base, axis=0)
    rk = np.empty_like(base)
    ranks = np.linspace(0, 1, len(base)).astype('float32')
    for d in range(base.shape[1]):
        rk[order[:, d], d] = ranks
    rank = (rk - 0.5).astype('float32')
    return dict(base=base, df=df, z=z,
                z3=np.clip(z, -3, 3).astype('float32'), rank=rank), es


def collect(recs, REF):
    items = []
    for r in recs:
        B, es = file_blocks(r)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        items.append(dict(file=r['file'], subject=r['subject'], action=r['action'],
                          es=es, B=B, core=cm[es]))
    return items


def fit_bce(Xtr, ytr, seed=0, epochs=40, hidden=(256, 64), dropout=0.3, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]; layers = []
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, 1)]
    clf = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr.astype('float32'))
    swt = None if sw is None else torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logit = clf(Xt[b]).squeeze(1)
            l = F.binary_cross_entropy_with_logits(logit, yt[b], reduction='none')
            loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict(clf, X):
    with torch.no_grad():
        return torch.sigmoid(clf(torch.from_numpy(X)).squeeze(1)).numpy()


def run_cv(cache, tokens, label):
    # 拼装全部窗口特征
    Xs, ys, fs, es_all, ss, cores = [], [], [], [], [], []
    for it in cache:
        Xs.append(np.concatenate([it['B'][t] for t in tokens], 1).astype('float32'))
        n = len(it['es']); ys.append(np.full(n, it['action'], dtype=object))
        fs.append(np.full(n, it['file'], dtype=object)); es_all.append(it['es'])
        ss.append(np.full(n, it['subject'])); cores.append(it['core'])
    X = np.concatenate(Xs); y = np.concatenate(ys); f = np.concatenate(fs)
    e = np.concatenate(es_all); s = np.concatenate(ss); core = np.concatenate(cores)
    inst = np.array([int(re.search(r'_?(\d)\.npz$', str(x)).group(1)) for x in f])
    pa = np.full(len(X), np.nan)
    for fold in (1, 2, 3):
        for sj in (1, 2, 3):
            tr = (inst != fold) & (s == sj)
            te = (inst == fold) & (s == sj)
            if te.sum() == 0 or tr.sum() == 0:
                continue
            mu = X[tr].mean(0); sd = np.maximum(X[tr].std(0), 1e-6)
            Xtr = ((X[tr] - mu) / sd).astype('float32')
            Xte = ((X[te] - mu) / sd).astype('float32')
            cnt = {fh: int((f[tr] == fh).sum()) for fh in np.unique(f[tr])}
            sw = np.array([1.0 / cnt[fh] for fh in f[tr]], dtype='float32')
            sw = sw / sw.mean()
            clf = fit_bce(Xtr, core[tr].astype(int), seed=0, epochs=40, sw=sw)
            pa[te] = predict(clf, Xte)
            print('    %s fold%d subj%d done' % (label, fold, sj), flush=True)
    assert np.isfinite(pa).all()
    pg = np.empty_like(pa)
    for fh in np.unique(f):
        ii = np.flatnonzero(f == fh)
        pg[ii] = smooth_gauss(pa[ii], f[ii], e[ii], 31)
    sel5 = (e % 5 == 4)
    nf = np.array([yy != 'stand' for yy in y])
    row = '%-14s D=%4d | raw %.4f gauss31 %.4f sel5 %.4f | 动作文件 %.4f' % (
        label, X.shape[1], auroc(pa, core), auroc(pg, core),
        auroc(pg[sel5], core[sel5]), auroc(pg[nf], core[nf]))
    print(row, flush=True)
    per = []
    for a in sorted(set(y.tolist())):
        m = y == a
        if core[m].sum() in (0, m.sum()):
            per.append('%s:--' % a[:10])
        else:
            per.append('%s:%.3f' % (a[:10], auroc(pg[m], core[m])))
    print('    per-action: ' + ' '.join(per), flush=True)
    return row, per, pa, pg


def main():
    torch.set_num_threads(4)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    cache = collect(train + val, REF)
    print('cached %d files' % len(cache), flush=True)
    variants = [
        ('base', ['base']),
        ('df', ['base', 'df']),
        ('df_z', ['base', 'df', 'z']),
        ('df_z3', ['base', 'df', 'z3']),
        ('df_rank', ['base', 'df', 'rank']),
        ('df_z_rank', ['base', 'df', 'z', 'rank']),
    ]
    lines = []
    for label, tokens in variants:
        r, per, _, _ = run_cv(cache, tokens, label)
        lines.append(r + '\n    ' + ' '.join(per))
    with open(osp.join(RES, 'setting1_v8_active_cv.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
