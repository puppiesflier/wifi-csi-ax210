"""v8 动作分类 3 折文件实例 CV: p12 基线 / 通道增益增强 / 与 kNN 概率集成 (重点 walk)."""
import os.path as osp
import re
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
    Tn = len(amp); es = np.arange(19, Tn)
    F = []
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


def make_clf(dim, n_cls, hidden=(256, 64), dropout=0.3):
    layers = []; d = dim
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, n_cls)]
    return torch.nn.Sequential(*layers)


def fit_ce(Xn, y, mu, sd, seed=0, epochs=40, dropout=0.3, sw=None, aug=False, aug_sigma=0.12):
    torch.manual_seed(seed); np.random.seed(seed)
    n_cls = int(y.max()) + 1
    clf = make_clf(Xn.shape[1], n_cls, dropout=dropout)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xn.astype('float32'))
    yt = torch.from_numpy(y.astype('int64'))
    swt = torch.from_numpy(sw.astype('float32'))
    mut = torch.from_numpy(mu.astype('float32'))
    sdt = torch.from_numpy(sd.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            xb = Xt[b]
            l = F.cross_entropy(clf(xb), yt[b], reduction='none')
            if aug:
                B = xb.shape[0]
                g = torch.exp(aug_sigma * torch.randn(B, 192)).clamp(0.65, 1.5)
                G = torch.cat([g, g, g], 1)
                xraw = xb * sdt[None] + mut[None]
                xaug = ((xraw * G) - mut[None]) / sdt[None]
                l2 = F.cross_entropy(clf(xaug), yt[b], reduction='none')
                l = 0.5 * (l + l2)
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
    print('loaded %d files' % len(items), flush=True)
    classes_all = {sj: sorted(set(it['y'] for it in items if it['s'] == sj))
                   for sj in (1, 2, 3)}
    cfg_list = [('base', False, 0.3), ('aug', True, 0.3), ('aug_drop45', True, 0.45)]
    # 保存每个 cfg 的文件级概率
    file_prob = {nm: {} for nm, _, _ in cfg_list}
    file_prob_log = {nm: {} for nm, _, _ in cfg_list}
    knn_prob = {}
    for nm, aug, drop in cfg_list:
        for fold in (1, 2, 3):
            for sj in (1, 2, 3):
                classes = classes_all[sj]
                c2i = {a: i for i, a in enumerate(classes)}
                tr = [it for it in items if it['s'] == sj and it['inst'] != fold]
                te = [it for it in items if it['s'] == sj and it['inst'] == fold]
                if not tr or not te:
                    continue
                Xtr = np.concatenate([it['X'] for it in tr], 0)
                ytr = np.concatenate([np.full(len(it['X']), c2i[it['y']])
                                      for it in tr])
                mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 1e-6)
                Xn = ((Xtr - mu) / sd).astype('float32')
                ccnt = np.bincount(ytr, minlength=len(classes)).astype('float32')
                sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32')
                sw = sw / sw.mean()
                clf = fit_ce(Xn, ytr, mu, sd, seed=0, epochs=40, dropout=drop,
                             sw=sw, aug=aug)
                with torch.no_grad():
                    for it in te:
                        Xe = ((it['X'] - mu) / sd).astype('float32')
                        p = torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy()
                        ps = smooth_box(p, 21)
                        file_prob[nm][it['f']] = (classes, ps.mean(0).copy())
                        file_prob_log[nm][it['f']] = (
                            classes, np.log(np.clip(ps, 1e-9, 1)).mean(0))
                # kNN 概率 (使用 base 原始特征, 标准化同上)
                if nm == 'base':
                    Xtr_s = Xn[::3]
                    ytr_s = ytr[::3]
                    for it in te:
                        Xe = ((it['X'] - mu) / sd).astype('float32')[::5]
                        d = (Xe ** 2).sum(1)[:, None] + (Xtr_s ** 2).sum(1)[None] \
                            - 2 * Xe @ Xtr_s.T
                        k = 15
                        nn = np.argpartition(d, k, axis=1)[:, :k]
                        cnt = np.zeros(len(classes))
                        for row in nn:
                            for j in row:
                                cnt[ytr_s[j]] += 1
                        knn_prob[it['f']] = (classes, cnt / cnt.sum())
        print('cfg %s done' % nm, flush=True)

    def evaluate(pred_fn, label, show_walk=True):
        accs = []; per = {}
        for it in items:
            if it['y'] == 'stand':
                continue
            pr = pred_fn(it['f'])
            ok = pr == it['y']; accs.append(ok)
            per.setdefault(it['y'], []).append((it['y'], pr))
        print('  %-24s acc(动作文件) %.3f' % (label, np.mean(accs)))
        if show_walk:
            for a in ('left_and_right_walk', 'front_walk', 'lie'):
                lst = per[a]; cnt = {}
                for g, p in lst:
                    cnt[p] = cnt.get(p, 0) + 1
                print('      %-20s acc %.2f (%d/%d) preds %s' % (
                    a, sum(1 for g, p in lst if g == p) / len(lst),
                    sum(1 for g, p in lst if g == p), len(lst), cnt))

    for nm, _, _ in cfg_list:
        evaluate(lambda fh, nm=nm: file_prob[nm][fh][0][int(file_prob[nm][fh][1].argmax())],
                 nm + '_mean')
        evaluate(lambda fh, nm=nm: file_prob_log[nm][fh][0][int(file_prob_log[nm][fh][1].argmax())],
                 nm + '_logmean')
    # MLP base + kNN 概率集成
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        def fn(fh, w=w):
            cls, pm = file_prob['base'][fh]
            _, pk = knn_prob[fh]
            sc = (1 - w) * pm + w * pk
            return cls[int(sc.argmax())]
        evaluate(fn, 'ens_mlp+knn w=%.1f' % w)
    # base + aug 概率平均
    def fn_avg(fh):
        cls, p1 = file_prob['base'][fh]
        _, p2 = file_prob['aug'][fh]
        sc = 0.5 * p1 + 0.5 * p2
        return cls[int(sc.argmax())]
    evaluate(fn_avg, 'avg base+aug')
    np.savez_compressed(osp.join(RES, 'setting1_v8_action_cv_probs.npz'),
                        **{'%s|%s' % (nm, fh): v[1]
                           for nm in file_prob for fh, v in file_prob[nm].items()})


if __name__ == '__main__':
    main()
