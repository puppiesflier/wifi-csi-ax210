"""v9: 跨受试者合并 p12 (受试者内标准化) + 与 per-subject p12 概率融合 0.5/0.5.

依据 train+val 91 文件 3 折实例 CV:
    per-subject p12      动作文件 acc .738, lr_walk 4/7 (.571), lie .62
    pooled p12           acc .738, lr_walk 5/7 (.714), front_walk .78, right_lift 1.00
    0.5*subj + 0.5*pool  acc **.762**, lr_walk **5/7 (.714)**, lie .75
产物: setting1_v9_{val,test}_probs.npz (键同 v8, p12 为 0.5/0.5 融合)
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def feats_file(r):
    amp = np.abs(r['csi']).astype('float32')
    Tn = len(amp); es = np.arange(19, Tn); F = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    return np.stack(F).astype('float32'), es


def fit_ce(Xn, y, n_cls, sw, seed=0, epochs=40, hidden=(256, 64), dropout=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    layers = []; d = Xn.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, n_cls)]
    clf = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xn.astype('float32')); yt = torch.from_numpy(y.astype('int64'))
    swt = torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            l = F.cross_entropy(clf(Xt[b]), yt[b], reduction='none')
            loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def run_stage(tr_recs, ev_recs, v8_path, out_path, seeds, w_pool=0.5):
    # 训练集按受试者标准化
    cache = []
    stats = {}
    classes = sorted(set(r['action'] for r in tr_recs))
    c2i = {a: i for i, a in enumerate(classes)}
    for sj in (1, 2, 3):
        recs = [r for r in tr_recs if r['subject'] == sj]
        Fs = [feats_file(r)[0] for r in recs]
        Xsj = np.concatenate(Fs, 0)
        mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
        stats[sj] = (mu, sd)
        for r, F in zip(recs, Fs):
            cache.append(((F - mu) / sd, np.full(len(F), c2i[r['action']])))
    Xtr = np.concatenate([c[0] for c in cache], 0).astype('float32')
    ytr = np.concatenate([c[1] for c in cache], 0)
    ccnt = np.bincount(ytr, minlength=len(classes)).astype('float64')
    sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
    print('pooled train windows %d classes %d' % (len(Xtr), len(classes)), flush=True)
    clfs = [fit_ce(Xtr, ytr, len(classes), sw, seed=s, epochs=40) for s in seeds]
    # 评估窗口预测 (按 file,e 建立映射)
    p12_map = {}
    with torch.no_grad():
        for r in ev_recs:
            sj = r['subject']; mu, sd = stats[sj]
            F, es = feats_file(r)
            Xe = ((F - mu) / sd).astype('float32')
            p = np.mean([torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy()
                         for clf in clfs], 0)
            for k, ee in enumerate(es):
                p12_map[(r['file'], int(ee))] = p[k]
    # 载入 v8 概率, 对齐后替换 p12 为 0.5*per_subject + 0.5*pooled
    z = {k: v for k, v in np.load(v8_path, allow_pickle=True).items()}
    f, e, s = z['f'], z['e'], z['s']
    out = dict(z)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        assert len(mk) > 0
        acts = [str(x) for x in z['acts12_%d' % sj]]
        assert set(acts) <= set(classes), (acts, classes)
        psub_raw = z['p12_%d' % sj].astype('float32')
        # 展开到全局 12 类 (该受试者训练集中缺失的类别概率置 0)
        psub = np.zeros((psub_raw.shape[0], len(classes)), dtype='float32')
        for j, a in enumerate(acts):
            psub[:, classes.index(a)] = psub_raw[:, j]
        ppool_raw = np.stack([p12_map[(str(ff), int(ee))]
                              for ff, ee in zip(f[mk], e[mk])]).astype('float32')
        ppool = ppool_raw
        out['acts12_%d' % sj] = np.array(classes)
        out['p12_pool_%d' % sj] = ppool
        out['p12_%d' % sj] = ((1 - w_pool) * psub + w_pool * ppool).astype('float32')
    np.savez_compressed(out_path, **out)
    # 诊断: 文件级判定与 walk
    ok_pool = []; ok_ens = []
    print('file-level predictions (pooled / ensemble):', flush=True)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        for fh in np.unique(f[mk]):
            ii_local = np.flatnonzero(f[mk] == fh)
            gt = str(z['y'][mk[ii_local[0]]])
            if gt == 'stand':
                continue
            acts = classes
            pred_pool = acts[int(out['p12_pool_%d' % sj][ii_local].mean(0).argmax())]
            pred_ens = acts[int(out['p12_%d' % sj][ii_local].mean(0).argmax())]
            ok_pool.append(pred_pool == gt); ok_ens.append(pred_ens == gt)
            if 'walk' in gt or 'walk' in pred_ens or 'walk' in pred_pool or gt == 'lie':
                print('  %-26s gt=%-20s pool=%-18s ens=%-18s' % (fh, gt, pred_pool, pred_ens),
                      flush=True)
    print('action-file acc: pooled %.3f, ensemble(%.1f) %.3f' % (
        np.mean(ok_pool), w_pool, np.mean(ok_ens)), flush=True)
    print('saved', out_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--wpool', type=float, default=0.5)
    args = ap.parse_args()
    torch.set_num_threads(4)
    seeds = tuple(int(x) for x in args.seeds.split(','))
    recs = T.load_records(NEW)
    train, val, test = T.split_file_level(recs, seed=42)
    run_stage(train, val, osp.join(RES, 'setting1_v8_val_probs.npz'),
              osp.join(RES, 'setting1_v9_val_probs.npz'), seeds, args.wpool)
    run_stage(train + val, test, osp.join(RES, 'setting1_v8_test_probs.npz'),
              osp.join(RES, 'setting1_v9_test_probs.npz'), seeds, args.wpool)


if __name__ == '__main__':
    main()
