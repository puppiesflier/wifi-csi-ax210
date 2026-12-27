"""Setting 1 优化 v8: 活跃头加入文件内秩特征 (df_z_rank, 2304 维) + 保留 p12 动作头.

依据 train+val 91 文件 3 折文件实例 CV (覆盖全部 12 类动作, 不含 test):
    base .7732 / df .7648 / df_z .7733 / df_rank .7769 / **df_z_rank .7903** (动作文件 .7817)
    left_lift 逐动作 AUROC: base .337 / df_z .456 / df_z_rank **.571**
动作头 p12 不变 (base20, 类别均衡, 3 seeds).
"""
import argparse
import os.path as osp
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


def file_feats_v8(r):
    amp = np.abs(r['csi']).astype('float32')
    n = len(amp)
    es = np.arange(19, n)
    F = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    base = np.stack(F).astype('float32')
    nw = base.shape[0]; D = base.shape[1]
    med = np.median(base, 0)
    sd = np.maximum(np.median(np.abs(base - med), 0) * 1.4826, 1e-3)
    z = np.clip((base - med) / sd, -10, 10).astype('float32')
    df = (base - med).astype('float32')
    order = np.argsort(base, axis=0)
    rk = np.empty_like(order, dtype='float32')
    rk[order, np.arange(D)[None, :]] = np.arange(nw, dtype='float32')[:, None]
    rank = (rk / max(nw - 1, 1) - 0.5).astype('float32')
    act = np.concatenate([base, df, z, rank], 1).astype('float32')
    return dict(base=base, act=act), es


def collect(recs, REF):
    items = []
    for r in recs:
        B, es = file_feats_v8(r)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        items.append(dict(file=r['file'], subject=r['subject'], action=r['action'],
                          es=es, base=B['base'], act=B['act'], core=cm[es]))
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
    swt = torch.from_numpy(sw.astype('float32'))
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


def fit_ce(Xtr, ytr, n_cls, seed=0, epochs=40, hidden=(256, 64), dropout=0.3, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]; layers = []
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, n_cls)]
    clf = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()
    swt = torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logits = clf(Xt[b])
            l = F.cross_entropy(logits, yt[b], reduction='none')
            loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict_prob(clf, X):
    with torch.no_grad():
        return torch.sigmoid(clf(torch.from_numpy(X)).squeeze(1)).numpy()


def predict_softmax(clf, X):
    with torch.no_grad():
        return torch.softmax(clf(torch.from_numpy(X)), 1).numpy()


def stack_split(items, subject):
    Xb, Xa, y, f, e, core = [], [], [], [], [], []
    for it in items:
        if it['subject'] != subject:
            continue
        Xb.append(it['base']); Xa.append(it['act'])
        n = len(it['es'])
        y.append(np.array([it['action']] * n)); f.append(np.array([it['file']] * n))
        e.append(it['es']); core.append(it['core'])
    return (np.concatenate(Xb), np.concatenate(Xa), np.concatenate(y),
            np.concatenate(f), np.concatenate(e), np.concatenate(core).astype(bool))


def run_stage(tr_recs, ev_recs, out_path, REF, seeds):
    print('collecting train %d / eval %d files ...' % (len(tr_recs), len(ev_recs)), flush=True)
    TR = collect(tr_recs, REF); EV = collect(ev_recs, REF)
    print('collect done; training per subject ...', flush=True)
    f_all = np.concatenate([np.array([it['file']] * len(it['es'])) for it in EV])
    e_all = np.concatenate([it['es'] for it in EV])
    y_all = np.concatenate([np.array([it['action']] * len(it['es'])) for it in EV])
    s_all = np.concatenate([np.full(len(it['es']), it['subject']) for it in EV])
    core_all = np.concatenate([it['core'] for it in EV]).astype('int8')
    out = dict(f=f_all, e=e_all, y=y_all, s=s_all, core=core_all)
    for sj in (1, 2, 3):
        Xb, Xa, y, f, e, core = stack_split(TR, sj)
        Eb, Ea, _, _, _, _ = stack_split(EV, sj)
        acts12 = sorted(set(y.tolist()))
        # active head (df_z_rank, 文件均衡)
        mu = Xa.mean(0); sd = np.maximum(Xa.std(0), 1e-6)
        Xan = ((Xa - mu) / sd).astype('float32')
        Ean = ((Ea - mu) / sd).astype('float32')
        cnt = {fh: int((f == fh).sum()) for fh in np.unique(f)}
        sw = np.array([1.0 / cnt[fh] for fh in f], dtype='float32'); sw /= sw.mean()
        pa = np.mean([predict_prob(fit_bce(Xan, core.astype(int), seed=s_, epochs=40, sw=sw),
                                   Ean) for s_ in seeds], 0).astype('float32')
        # action head p12 (base20, 类别均衡)
        mu2 = Xb.mean(0); sd2 = np.maximum(Xb.std(0), 1e-6)
        Xbn = ((Xb - mu2) / sd2).astype('float32')
        Ebn = ((Eb - mu2) / sd2).astype('float32')
        a2i = {a: i for i, a in enumerate(acts12)}
        yi = np.array([a2i[a] for a in y], dtype='int64')
        ccnt = np.bincount(yi, minlength=len(acts12)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[yi], 1.0)).astype('float32'); swc /= swc.mean()
        p12 = np.mean([predict_softmax(
            fit_ce(Xbn, yi, len(acts12), seed=s_, epochs=40, sw=swc), Ebn)
            for s_ in seeds], 0).astype('float32')
        out['pa_%d' % sj] = pa
        out['p12_%d' % sj] = p12
        out['acts12_%d' % sj] = np.array(acts12)
        print('subj%d: train win %d, eval win %d' % (sj, len(Xa), len(Ea)), flush=True)
    np.savez_compressed(out_path, **out)
    print('saved', out_path, 'n windows', len(f_all), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='both', choices=['val', 'test', 'both'])
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()
    torch.set_num_threads(4)
    seeds = tuple(int(x) for x in args.seeds.split(','))
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    if args.stage in ('val', 'both'):
        run_stage(train, val, osp.join(RES, 'setting1_v8_val_probs.npz'), REF, seeds)
    if args.stage in ('test', 'both'):
        run_stage(train + val, test, osp.join(RES, 'setting1_v8_test_probs.npz'), REF, seeds)


if __name__ == '__main__':
    main()
