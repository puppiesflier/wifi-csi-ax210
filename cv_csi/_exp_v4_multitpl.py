"""步骤4 预研: 动作核心帧相位子模板 (k-means K=2/3/4) + 真值最近子模板 oracle 上限."""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
import exp_setting1_v4 as V4

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(NEW)
REF = T.standing_ref_poses(recs); M.REF = REF
train, val, test = T.split_file_level(recs, seed=42)


def kmeans(X, k, seed=0, iters=30):
    rng = np.random.RandomState(seed)
    n = len(X)
    if n <= k:
        return X.copy(), np.arange(n)
    # kmeans++ init
    cent = [X[rng.randint(n)]]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, 1) for c in cent], 0)
        p = d2 / max(d2.sum(), 1e-12)
        cent.append(X[rng.choice(n, p=p)])
    C = np.stack(cent)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newC = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    return C, d.argmin(1)


def build_multi(split_recs, REF, K):
    """每个 (subj,action) 用 split_recs 的动作核心帧做 K 子模板."""
    out = {}
    for subj in (1, 2, 3):
        for a in sorted(set(r['action'] for r in split_recs if r['subject'] == subj)):
            if a == 'stand':
                continue
            X = []
            for r in split_recs:
                if r['subject'] != subj or r['action'] != a:
                    continue
                cm = V4.core_mask(r['kps'], REF[subj], a)
                if cm.sum() >= 5:
                    X.append(r['kps'][cm])
            if not X:
                continue
            X = np.concatenate(X, 0).reshape(-1, 30)
            C, _ = kmeans(X, K, seed=0)
            out[(subj, a)] = C.reshape(K, 15, 2).astype('float32')
    return out


def eval_multi(split_recs, tpl, rest, multi, REF):
    Ps, Ys, Ms, Ss, ys = [], [], [], [], []
    for r in split_recs:
        ref = REF[r['subject']]
        cm = V4.core_mask(r['kps'], ref, r['action'])
        n = len(r['kps'])
        for e in range(4, n, 5):
            if cm[e] and (r['subject'], r['action']) in multi:
                cand = multi[(r['subject'], r['action'])]
                d = ((cand.reshape(len(cand), -1) - r['kps'][e].reshape(1, -1)) ** 2).sum(1)
                P = cand[int(d.argmin())]
            elif cm[e]:
                P = tpl.get((r['subject'], r['action']), ref)
            else:
                P = rest.get((r['subject'], r['action']), rest[(r['subject'], 'stand')])
            Ps.append(P); Ys.append(r['kps'][e]); Ms.append(r['label_mask'][e])
            Ss.append(r['subject']); ys.append(r['action'])
    P = np.stack(Ps).astype('float32'); Y = np.stack(Ys).astype('float32')
    M_ = np.stack(Ms); S = np.array(Ss); y = np.array(ys)
    rr = M.eval_combined(P, Y, M_, S, REF)
    per = {}
    for a in sorted(set(y.tolist())):
        m = y == a
        per[a] = M.eval_combined(P[m], Y[m], M_[m], S[m], REF)
    return rr, per


tpl_te = V4.core_templates_from(train + val, REF)
rest_te = V4.rest_templates_from(train + val, REF)
print('=== test 多模板 oracle (te 用 train+val 建模板, 真值选最近子模板) ===')
for K in (1, 2, 3, 4):
    if K == 1:
        multi = {k: v[None] for k, v in tpl_te.items() if k[1] != 'stand'}
    else:
        multi = build_multi(train + val, REF, K)
    rr, per = eval_multi(test, tpl_te, rest_te, multi, REF)
    print('K=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f | %s' % (
        K, rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3'],
        ' '.join('%s %.3f' % (a[:6], per[a]['pck']) for a in
                 ('lie', 'squat', 'left_and_right_walk', 'sit', 'both_lift', 'left_lift'))))
