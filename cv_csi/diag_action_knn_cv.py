"""3 折文件实例 CV: 窗口特征 kNN / 类质心 文件级动作分类 (numpy-only, 无 torch)."""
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
        if not osp.isdir(d):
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
    return (set(files[i] for i in idx[:n_tr]),
            set(files[i] for i in idx[n_tr:n_tr + n_va]),
            set(files[i] for i in idx[n_tr + n_va:]))


def feats_of(path, mode='base'):
    z = np.load(path, allow_pickle=True)
    A = np.abs(z['csi']).astype('float32')
    T = len(A)
    F = []
    for e in range(19, T):
        seg = A[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    F = np.stack(F).astype('float32')
    if mode == 'base':
        return F
    med = np.median(F, 0)
    sd = np.maximum(np.median(np.abs(F - med), 0) * 1.4826, 1e-3)
    Z = np.clip((F - med) / sd, -10, 10).astype('float32')
    if mode == 'z':
        return np.concatenate([F, Z], 1)
    if mode == 'df_z':
        return np.concatenate([F, F - med, Z], 1)
    raise ValueError(mode)


def instance_of(fn):
    m = re.search(r'_?(\d)\.npz$', fn)
    return int(m.group(1))


def eval_mode(feats, metas, mode):
    # 三折实例 CV: 每折/受试者用其余文件训练, 评估该折文件
    pred_mean = {}
    pred_knn = {}
    for fold in (1, 2, 3):
        for sj in (1, 2, 3):
            tr_idx = [i for i, r in enumerate(metas) if r['subject'] == sj
                      and instance_of(r['file']) != fold]
            te_idx = [i for i, r in enumerate(metas) if r['subject'] == sj
                      and instance_of(r['file']) == fold]
            if not tr_idx or not te_idx:
                continue
            Xtr = np.concatenate([feats[i] for i in tr_idx], 0)
            ytr = np.concatenate([np.array([metas[i]['action']] * len(feats[i]))
                                  for i in tr_idx])
            classes = sorted(set(ytr.tolist()))
            a2i = {a: j for j, a in enumerate(classes)}
            yi = np.array([a2i[a] for a in ytr])
            mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 1e-6)
            Xn = ((Xtr - mu) / sd).astype('float32')
            # 类质心
            cents = np.stack([Xn[yi == j].mean(0) for j in range(len(classes))])
            # 每类取最多 1500 窗做 kNN (控制内存/时间)
            sel_kn = []
            for j in range(len(classes)):
                jj = np.flatnonzero(yi == j)
                if len(jj) > 1200:
                    jj = jj[np.linspace(0, len(jj) - 1, 1200).astype(int)]
                sel_kn.append(jj)
            sel_kn = np.concatenate(sel_kn)
            Xk = Xn[sel_kn]; yk = yi[sel_kn]
            for i in te_idx:
                Xt = ((feats[i] - mu) / sd).astype('float32')
                # 类质心: 负均方距离
                d2 = ((Xt[:, None, :] - cents[None]) ** 2).sum(-1)  # (n, C)
                score = -d2.mean(0)
                pred_mean[metas[i]['file']] = classes[int(score.argmax())]
                # kNN: 每 5 帧采样一次
                Xs = Xt[::5]
                d = (Xs ** 2).sum(1)[:, None] + (Xk ** 2).sum(1)[None] - 2 * Xs @ Xk.T
                k = 15
                nn = np.argpartition(d, k, axis=1)[:, :k]
                votes = np.zeros(len(classes))
                for row in nn:
                    for idx in row:
                        votes[yk[idx]] += 1
                pred_knn[metas[i]['file']] = classes[int(votes.argmax())]
    for nm, pred in (('centroid', pred_mean), ('knn', pred_knn)):
        accs = []; per = {}
        for r in metas:
            fh = r['file']
            if r['action'] == 'stand':
                continue
            ok = pred[fh] == r['action']
            accs.append(ok)
            per.setdefault(r['action'], []).append((r['action'], pred[fh]))
        print('  %-10s acc(动作文件) %.3f' % (nm, np.mean(accs)))
        for a in sorted(per):
            if a in ('left_and_right_walk', 'front_walk', 'lie', 'right_turn', 'left_turn'):
                preds = {}
                for g, p in per[a]:
                    preds[p] = preds.get(p, 0) + 1
                print('      %-20s acc %.2f (%d/%d) preds %s' % (
                    a, sum(1 for g, p in per[a] if g == p) / len(per[a]),
                    sum(1 for g, p in per[a] if g == p), len(per[a]), preds))


def main():
    recs = load_meta()
    tr, va, te = split_files([r['file'] for r in recs])
    metas = [r for r in recs if r['file'] in (tr | va)]
    print('files', len(metas), 'actions', len(set(r['action'] for r in metas)))
    for mode in ('base', 'z'):
        feats = [feats_of(r['path'], mode) for r in metas]
        print('== mode', mode, 'dim', feats[0].shape[1], '==', flush=True)
        eval_mode(feats, metas, mode)
    # 测试集 walk 文件也看 (不用于选型, 仅与 CV 对照)
    print('\ntest walk files:', [r['file'] for r in recs if r['file'] in te
                                 and 'walk' in r['action']])


if __name__ == '__main__':
    main()
