"""3 折实例 CV: 跨受试者合并训练的 kNN/质心 动作分类 (重点 walk)."""
import os
import os.path as osp
import random
import re
import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def load_meta():
    recs = []
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.npz'):
                recs.append(dict(file=fn, action=act, subject=int(fn[0]),
                                 path=osp.join(d, fn)))
    return recs


def split_files(files, seed=42):
    files = sorted(files); n = len(files)
    n_tr = int(np.floor(0.7 * n)); n_va = int(np.floor(0.15 * n))
    idx = list(range(n)); rng = random.Random(seed); rng.shuffle(idx)
    return set(files[i] for i in idx[:n_tr]) | set(files[i] for i in idx[n_tr:n_tr + n_va])


def feats_of(path, mode='base'):
    z = np.load(path, allow_pickle=True)
    A = np.abs(z['csi']).astype('float32')
    T = len(A); F = []
    for e in range(19, T):
        seg = A[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    F = np.stack(F).astype('float32')
    if mode in ('z', 'basefilez'):
        med = np.median(F, 0)
        sd = np.maximum(np.median(np.abs(F - med), 0) * 1.4826, 1e-3)
        Z = np.clip((F - med) / sd, -10, 10).astype('float32')
        return Z if mode == 'z' else np.concatenate([F, Z], 1)
    return F


def inst(fn):
    return int(re.search(r'_?(\d)\.npz$', fn).group(1))


def main():
    recs = load_meta()
    trva = split_files([r['file'] for r in recs])
    metas = [r for r in recs if r['file'] in trva]
    for mode in ('base', 'z', 'basefilez'):
        feats = [feats_of(r['path'], mode) for r in metas]
        pred_c = {}; pred_k = {}
        for fold in (1, 2, 3):
            tr = [i for i, r in enumerate(metas) if inst(r['file']) != fold]
            te = [i for i, r in enumerate(metas) if inst(r['file']) == fold]
            # 每个受试者单独标准化后再合并
            Xtr_list = []; ytr_list = []
            for sj in (1, 2, 3):
                ids = [i for i in tr if metas[i]['subject'] == sj]
                if not ids:
                    continue
                X = np.concatenate([feats[i] for i in ids], 0)
                mu = X.mean(0); sd = np.maximum(X.std(0), 1e-6)
                for i in ids:
                    Xtr_list.append((feats[i] - mu) / sd)
                    ytr_list.extend([metas[i]['action']] * len(feats[i]))
            Xtr = np.concatenate(Xtr_list, 0).astype('float32')
            ytr = np.array(ytr_list)
            classes = sorted(set(ytr.tolist()))
            a2i = {a: j for j, a in enumerate(classes)}
            yi = np.array([a2i[a] for a in ytr])
            cents = np.stack([Xtr[yi == j].mean(0) for j in range(len(classes))])
            sel = []
            for j in range(len(classes)):
                jj = np.flatnonzero(yi == j)
                if len(jj) > 300:
                    jj = jj[np.linspace(0, len(jj) - 1, 300).astype(int)]
                sel.append(jj)
            sel = np.concatenate(sel); Xk = Xtr[sel]; yk = yi[sel]
            for sj in (1, 2, 3):
                ids_tr = [i for i in tr if metas[i]['subject'] == sj]
                Xsj = np.concatenate([feats[i] for i in ids_tr], 0)
                mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
                for i in te:
                    if metas[i]['subject'] != sj:
                        continue
                    Xt = ((feats[i] - mu) / sd).astype('float32')
                    d2 = ((Xt[:, None, :] - cents[None]) ** 2).sum(-1)
                    pred_c[metas[i]['file']] = classes[int((-d2.mean(0)).argmax())]
                    Xs = Xt[::10]
                    d = (Xs ** 2).sum(1)[:, None] + (Xk ** 2).sum(1)[None] - 2 * Xs @ Xk.T
                    k = 15
                    nn = np.argpartition(d, k, axis=1)[:, :k]
                    votes = np.zeros(len(classes))
                    for row in nn:
                        for idx in row:
                            votes[yk[idx]] += 1
                    pred_k[metas[i]['file']] = classes[int(votes.argmax())]
        for nm, pred in (('centroid', pred_c), ('knn', pred_k)):
            accs = []; per = {}
            for r in metas:
                if r['action'] == 'stand':
                    continue
                ok = pred[r['file']] == r['action']; accs.append(ok)
                per.setdefault(r['action'], []).append((r['action'], pred[r['file']]))
            print('%-8s %-8s acc %.3f' % (mode, nm, np.mean(accs)))
            for a in ('left_and_right_walk', 'front_walk', 'lie'):
                lst = per[a]; cnt = {}
                for g, p in lst:
                    cnt[p] = cnt.get(p, 0) + 1
                print('    %-20s %.2f (%d/%d) %s' % (
                    a, sum(1 for g, p in lst if g == p) / len(lst),
                    sum(1 for g, p in lst if g == p), len(lst), cnt))


if __name__ == '__main__':
    main()
