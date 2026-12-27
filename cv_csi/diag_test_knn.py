"""检查 per-subject / pooled kNN 在 test 上的文件级动作预测 (重点 walk)."""
import os
import os.path as osp
import random
import re
import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def load_all():
    recs = {}
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.npz'):
                recs[fn] = dict(file=fn, action=act, subject=int(fn[0]),
                                path=osp.join(d, fn))
    return recs


def feats(path):
    z = np.load(path, allow_pickle=True)
    A = np.abs(z['csi']).astype('float32'); T = len(A); F = []
    for e in range(19, T):
        seg = A[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    return np.stack(F).astype('float32')


def split_files(files, seed=42):
    files = sorted(files); n = len(files)
    n_tr = int(np.floor(0.7 * n)); n_va = int(np.floor(0.15 * n))
    idx = list(range(n)); rng = random.Random(seed); rng.shuffle(idx)
    return (set(files[i] for i in idx[:n_tr]),
            set(files[i] for i in idx[n_tr:n_tr + n_va]),
            set(files[i] for i in idx[n_tr + n_va:]))


def main():
    recs = load_all()
    tr, va, te = split_files(list(recs))
    trva = [recs[f] for f in sorted(tr | va)]
    te_files = [recs[f] for f in sorted(te)]
    X_trva = {r['file']: feats(r['path']) for r in trva}
    X_te = {r['file']: feats(r['path']) for r in te_files}
    print('loaded features', len(trva), len(te_files), flush=True)
    classes = sorted(set(r['action'] for r in trva))
    a2i = {a: i for i, a in enumerate(classes)}
    # 每受试者统计 (train+val) -> 合并训练集
    stats = {}; Xs_list = []; y_list = []
    for sj in (1, 2, 3):
        ids = [r for r in trva if r['subject'] == sj]
        Xsj = np.concatenate([X_trva[r['file']] for r in ids], 0)
        mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6); stats[sj] = (mu, sd)
        for r in ids:
            Xs_list.append((X_trva[r['file']] - mu) / sd)
            y_list.append(np.full(len(X_trva[r['file']]), a2i[r['action']]))
    Xpool = np.concatenate(Xs_list).astype('float32'); ypool = np.concatenate(y_list)
    # 每类抽样 300
    sel = []
    for j in range(len(classes)):
        jj = np.flatnonzero(ypool == j)
        if len(jj) > 300:
            jj = jj[np.linspace(0, len(jj) - 1, 300).astype(int)]
        sel.append(jj)
    sel = np.concatenate(sel); Xk = Xpool[sel]; yk = ypool[sel]
    # per-subject 训练池也抽样
    Xsub = {}; ysub = {}
    for sj in (1, 2, 3):
        ids = [r for r in trva if r['subject'] == sj]
        Xsj = np.concatenate([X_trva[r['file']] for r in ids], 0)
        ysj = np.concatenate([np.full(len(X_trva[r['file']]), a2i[r['action']])
                              for r in ids])
        mu, sd = stats[sj]
        Xn = ((Xsj - mu) / sd).astype('float32')
        ss = []
        for j in range(len(classes)):
            jj = np.flatnonzero(ysj == j)
            if len(jj) > 300:
                jj = jj[np.linspace(0, len(jj) - 1, 300).astype(int)]
            ss.append(jj)
        ss = np.concatenate(ss)
        Xsub[sj] = Xn[ss]; ysub[sj] = ysj[ss]
    for r in te_files:
        if r['action'] == 'stand':
            continue
        sj = r['subject']; mu, sd = stats[sj]
        Xt = ((X_te[r['file']] - mu) / sd).astype('float32')[::5]
        votes = {}
        for nm, Xk_, yk_ in (('pool', Xk, yk), ('sub', Xsub[sj], ysub[sj])):
            d = (Xt ** 2).sum(1)[:, None] + (Xk_ ** 2).sum(1)[None] - 2 * Xt @ Xk_.T
            k = 15
            nn = np.argpartition(d, k, axis=1)[:, :k]
            cnt = np.zeros(len(classes))
            for row in nn:
                for idx in row:
                    cnt[yk_[idx]] += 1
            votes[nm] = (classes[int(cnt.argmax())], cnt / cnt.sum())
        gt = r['action']
        if 'walk' in gt or votes['pool'][0] != gt or votes['sub'][0] != gt:
            print('%-28s gt=%-20s pool=%-18s sub=%-18s' % (
                r['file'], gt, votes['pool'][0], votes['sub'][0]), flush=True)
    # ensemble pool/sub kNN test acc
    okp = []; okm = []
    for r in te_files:
        if r['action'] == 'stand':
            continue
        sj = r['subject']; mu, sd = stats[sj]
        Xt = ((X_te[r['file']] - mu) / sd).astype('float32')[::5]
        vs = []
        for Xk_, yk_ in ((Xsub[sj], ysub[sj]), (Xk, yk)):
            d = (Xt ** 2).sum(1)[:, None] + (Xk_ ** 2).sum(1)[None] - 2 * Xt @ Xk_.T
            nn = np.argpartition(d, 15, axis=1)[:, :15]
            cnt = np.zeros(len(classes))
            for row in nn:
                for idx in row:
                    cnt[yk_[idx]] += 1
            vs.append(cnt / cnt.sum())
        okp.append(classes[int(vs[1].argmax())] == r['action'])
        okm.append(classes[int((vs[0] + vs[1]).argmax())] == r['action'])
    print('test action-file acc: pooled knn %.3f, sub+pool knn %.3f' % (
        np.mean(okp), np.mean(okm)))


if __name__ == '__main__':
    main()
