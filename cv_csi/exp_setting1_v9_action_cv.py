"""v9 动作头探索: 跨受试者合并训练 p12 (受试者内标准化) 3 折实例 CV, 重点 walk."""
import os.path as osp
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def feats_file(r):
    amp = np.abs(r['csi']).astype('float32')
    Tn = len(amp); es = np.arange(19, Tn); F = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    return np.stack(F).astype('float32'), es


def smooth_box(p, k=21):
    n = len(p); half = k // 2
    cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
    o = np.empty_like(p)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        o[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return o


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


def main():
    torch.set_num_threads(4)
    recs = T.load_records(NEW)
    train, val, test = T.split_file_level(recs, seed=42)
    trva = [r for r in recs if r['file'] in set(x['file'] for x in train + val)]
    items = []
    for r in trva:
        X, es = feats_file(r)
        items.append(dict(f=r['file'], s=r['subject'], y=r['action'], es=es, X=X,
                          inst=int(re.search(r'_?(\d)\.npz$', r['file']).group(1))))
    classes = sorted(set(it['y'] for it in items))
    c2i = {a: i for i, a in enumerate(classes)}
    print('classes', len(classes), 'files', len(items), flush=True)
    file_prob = {}
    for fold in (1, 2, 3):
        tr = [it for it in items if it['inst'] != fold]
        te = [it for it in items if it['inst'] == fold]
        # 每受试者训练集标准化参数
        stats = {}
        Xs_list = []; ys_list = []
        for sj in (1, 2, 3):
            ids = [it for it in tr if it['s'] == sj]
            Xsj = np.concatenate([it['X'] for it in ids], 0)
            mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
            stats[sj] = (mu, sd)
            for it in ids:
                Xs_list.append(((it['X'] - mu) / sd).astype('float32'))
                ys_list.append(np.full(len(it['X']), c2i[it['y']]))
        Xtr = np.concatenate(Xs_list); ytr = np.concatenate(ys_list)
        ccnt = np.bincount(ytr, minlength=len(classes)).astype('float64')
        sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
        clf = fit_ce(Xtr, ytr, len(classes), sw, seed=0, epochs=40)
        with torch.no_grad():
            for it in te:
                mu, sd = stats[it['s']]
                Xe = ((it['X'] - mu) / sd).astype('float32')
                p = torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy()
                ps = smooth_box(p, 21)
                file_prob[it['f']] = ps.mean(0)
        print('fold', fold, 'done', flush=True)
    accs = []; per = {}
    for it in items:
        if it['y'] == 'stand':
            continue
        pr = classes[int(file_prob[it['f']].argmax())]
        ok = pr == it['y']; accs.append(ok)
        per.setdefault(it['y'], []).append((it['y'], pr))
    print('pooled_p12 acc %.3f' % np.mean(accs))
    for a in sorted(per):
        if a in ('left_and_right_walk', 'front_walk', 'lie', 'left_lift', 'right_lift', 'squat'):
            lst = per[a]; cnt = {}
            for g, p in lst:
                cnt[p] = cnt.get(p, 0) + 1
            print('  %-20s %.2f (%d/%d) %s' % (
                a, sum(1 for g, p in lst if g == p) / len(lst),
                sum(1 for g, p in lst if g == p), len(lst), cnt))
    # 也看全集(含 stand)
    accs2 = [classes[int(file_prob[it['f']].argmax())] == it['y'] for it in items]
    print('pooled_p12 acc all files %.3f' % np.mean(accs2))
    np.savez_compressed(osp.join(r'D:\WiFi-CSI\results', 'setting1_v9_action_cv_probs.npz'),
                        **file_prob)


if __name__ == '__main__':
    main()
