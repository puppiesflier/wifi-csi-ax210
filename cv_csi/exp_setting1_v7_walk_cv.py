"""v7 walk 专项: 3 折文件实例 CV 下, 二分类 walk 检测器 (lr_walk vs rest, front_walk vs rest)."""
import os.path as osp
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v7 as V7             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def instance_of(fn):
    m = re.search(r'_?(\d)\.npz$', str(fn))
    return int(m.group(1))


def train_bin(X, ybin, seed=0, epochs=40, hidden=(256, 64), dropout=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    d = X.shape[1]; layers = []
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, 1)]
    clf = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); yt = torch.from_numpy(ybin.astype('float32'))
    n = len(Xt)
    npos = max(float(ybin.sum()), 1.0); nneg = max(float(len(ybin) - ybin.sum()), 1.0)
    pw = torch.tensor(nneg / npos)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logit = clf(Xt[b]).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def smooth_file(p, k=21):
    n = len(p); half = k // 2
    cs = np.concatenate([[0.0], np.cumsum(p)])
    o = np.empty(n)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        o[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return o


def main():
    torch.set_num_threads(4)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    trva = train + val
    items = V7.collect(trva, REF)
    f_all = np.concatenate([np.array([it['file']] * len(it['es'])) for it in items])
    e_all = np.concatenate([it['es'] for it in items])
    y_all = np.concatenate([np.array([it['action']] * len(it['es'])) for it in items])
    s_all = np.concatenate([np.full(len(it['es']), it['subject']) for it in items])
    X_all = np.concatenate([it['base'] for it in items])
    inst = np.array([instance_of(ff) for ff in f_all])
    print('data', X_all.shape, 'files', len(items), flush=True)
    targets = ['left_and_right_walk', 'front_walk']
    file_scores = {t: {} for t in targets}
    for fold in (1, 2, 3):
        for sj in (1, 2, 3):
            tr_m = (inst != fold) & (s_all == sj)
            te_m = (inst == fold) & (s_all == sj)
            if te_m.sum() == 0:
                continue
            mu = X_all[tr_m].mean(0); sd = np.maximum(X_all[tr_m].std(0), 1e-6)
            Xtr = ((X_all[tr_m] - mu) / sd).astype('float32')
            Xte = ((X_all[te_m] - mu) / sd).astype('float32')
            for t in targets:
                yb = (y_all[tr_m] == t).astype(int)
                if yb.sum() == 0:
                    continue
                clf = train_bin(Xtr, yb, seed=0)
                with torch.no_grad():
                    p = torch.sigmoid(clf(torch.from_numpy(Xte)).squeeze(1)).numpy()
                for fh in np.unique(f_all[te_m]):
                    ii = np.flatnonzero(f_all[te_m] == fh)
                    oo = ii[np.argsort(e_all[te_m][ii])]
                    ps = smooth_file(p[oo], 21)
                    file_scores[t][str(fh)] = (float(ps.mean()),
                                               str(y_all[te_m][ii[0]]), int(sj))
            print('fold %d subj %d done' % (fold, sj), flush=True)
    lines = []
    for t in targets:
        sc = file_scores[t]
        pos = [(fh, v[0]) for fh, v in sc.items() if v[1] == t]
        neg = [(fh, v[0]) for fh, v in sc.items() if v[1] != t]
        pos.sort(key=lambda x: -x[1]); neg.sort(key=lambda x: -x[1])
        lines.append('== walk detector %s: npos=%d ==' % (t, len(pos)))
        lines.append('  positives: ' + ' '.join('%s:%.3f' % (fh.replace('.npz', ''), v)
                                                for fh, v in pos))
        lines.append('  top negatives: ' + ' '.join('%s(%s):%.3f' % (
            fh.replace('.npz', ''), sc[fh][1], v) for fh, v in neg[:8]))
        for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            tp = sum(1 for _, v in pos if v > th); fp = sum(1 for _, v in neg if v > th)
            lines.append('  th=%.1f recall %d/%d fp %d/%d' % (th, tp, len(pos), fp, len(neg)))
    txt = '\n'.join(lines)
    print(txt)
    with open(osp.join(RES, 'setting1_v7_walk_cv.log'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
