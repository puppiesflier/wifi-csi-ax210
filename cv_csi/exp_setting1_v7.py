"""Setting 1 优化 v7: 相对特征活跃头 (df_z) + 全窗 12 类动作头 (p12, 类别均衡).

诊断 (v7 实验) 结论:
    - 活跃检测 AUROC: v4 base 0.67, v6 base+df 0.71 -> base+df+file_z (df_z) 0.755 raw,
      gauss 平滑 k=31 后 val AUROC 0.779; 文件级均衡权重更稳.
    - 文件级动作共识: 只用核心帧训练的 11 类 (p11) 仅 ~0.52; 用全部窗口 + stand 类
      训练的 12 类 (p12) 提升到 train+val 3折文件实例 CV 0.738 (base20 + 类别均衡);
      df_z 特征会丢失绝对姿态签名 (p12 0.548), 故动作头仍用 base20 特征.

用法:
    python exp_setting1_v7.py --stage val    # train75 -> val 概率
    python exp_setting1_v7.py --stage test   # train+val91 -> test 概率
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def file_feats_v7(r):
    amp = np.abs(r['csi']).astype('float32')
    n = len(amp)
    es = np.arange(19, n)
    F = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    base = np.stack(F).astype('float32')
    med = np.median(base, axis=0)
    sd = np.maximum(np.median(np.abs(base - med[None]), axis=0) * 1.4826, 1e-3)
    z = np.clip((base - med[None]) / sd[None], -10, 10).astype('float32')
    df = (base - med[None]).astype('float32')
    return dict(base=base, act=np.concatenate([base, df, z], 1)), es


def collect(recs, REF):
    """返回 list of dict (按文件)."""
    items = []
    for r in recs:
        B, es = file_feats_v7(r)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        items.append(dict(file=r['file'], subject=r['subject'], action=r['action'],
                          es=es, base=B['base'], act=B['act'], core=cm[es]))
    return items


def fit_bce(Xtr, ytr, seed=0, epochs=40, hidden=(256, 64), dropout=0.3, sw=None):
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
    swt = None if sw is None else torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logit = clf(Xt[b]).squeeze(1)
            if swt is None:
                loss = F.binary_cross_entropy_with_logits(logit, yt[b])
            else:
                l = F.binary_cross_entropy_with_logits(logit, yt[b], reduction='none')
                loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def fit_ce(Xtr, ytr, n_cls, seed=0, epochs=40, hidden=(256, 64), dropout=0.3, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]
    layers = []
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, n_cls)]
    clf = nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()
    swt = None if sw is None else torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logits = clf(Xt[b])
            if swt is None:
                loss = F.cross_entropy(logits, yt[b])
            else:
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
        y.append(np.array([it['action']] * n))
        f.append(np.array([it['file']] * n))
        e.append(it['es']); core.append(it['core'])
    return (np.concatenate(Xb), np.concatenate(Xa), np.concatenate(y),
            np.concatenate(f), np.concatenate(e),
            np.concatenate(core).astype(bool))


def run_stage(tr_recs, ev_recs, out_path, REF, seeds):
    print('collecting train %d / eval %d files ...' % (len(tr_recs), len(ev_recs)), flush=True)
    TR = collect(tr_recs, REF)
    EV = collect(ev_recs, REF)
    print('collect done; training per subject ...', flush=True)

    # 评估集全局数组 (与 v4 概率文件一致: 所有 stride1 窗口)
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
        si = acts12.index('stand')
        # ---------- active head (df_z 特征, 文件均衡权重) ----------
        mu = Xa.mean(0); sd = np.maximum(Xa.std(0), 1e-6)
        Xan = ((Xa - mu) / sd).astype('float32')
        Ean = ((Ea - mu) / sd).astype('float32')
        cnt = {fh: int((f == fh).sum()) for fh in np.unique(f)}
        sw = np.array([1.0 / cnt[fh] for fh in f], dtype='float32')
        sw = sw / sw.mean()
        pa_list = []
        for sd_ in seeds:
            clf = fit_bce(Xan, core.astype(int), seed=sd_, epochs=40, sw=sw)
            pa_list.append(predict_prob(clf, Ean))
        pa = np.mean(pa_list, 0).astype('float32')
        # ---------- action head p12 (base20 特征, 类别均衡, 全窗口) ----------
        mu2 = Xb.mean(0); sd2 = np.maximum(Xb.std(0), 1e-6)
        Xbn = ((Xb - mu2) / sd2).astype('float32')
        Ebn = ((Eb - mu2) / sd2).astype('float32')
        a2i = {a: i for i, a in enumerate(acts12)}
        yi = np.array([a2i[a] for a in y], dtype='int64')
        ccnt = np.bincount(yi, minlength=len(acts12)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[yi], 1.0)).astype('float32')
        swc = swc / swc.mean()
        p12_list = []
        for sd_ in seeds:
            clf = fit_ce(Xbn, yi, len(acts12), seed=sd_, epochs=40, sw=swc)
            p12_list.append(predict_softmax(clf, Ebn))
        p12 = np.mean(p12_list, 0).astype('float32')
        out['pa_%d' % sj] = pa
        out['p12_%d' % sj] = p12
        out['acts12_%d' % sj] = np.array(acts12)
        print('subj%d: train win %d, eval win %d, acts %s' % (
            sj, len(Xa), len(Ea), acts12), flush=True)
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
        run_stage(train, val, osp.join(RES, 'setting1_v7_val_probs.npz'), REF, seeds)
    if args.stage in ('test', 'both'):
        run_stage(train + val, test, osp.join(RES, 'setting1_v7_test_probs.npz'), REF, seeds)


if __name__ == '__main__':
    main()
