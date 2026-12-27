"""步骤4 预研: 用 A 组回归预测选相位子模板 (oracle 活跃/动作)."""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
import exp_setting1_v4 as V4

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(NEW)
REF = T.standing_ref_poses(recs); M.REF = REF
train, val, test = T.split_file_level(recs, seed=42)


def kmeans(X, k, seed=0, iters=30):
    rng = np.random.RandomState(seed)
    n = len(X)
    if n <= k:
        return X.copy(), np.arange(n)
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
    return C, None


def build_multi(split_recs, K):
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


def evaluate(split_recs, tpl, rest, multi, a_path, mode='argmin', sigma=0.05):
    A = np.load(a_path, allow_pickle=True)
    amap = {(str(A['src'][i]), int(A['frame'][i])): A['pred'][i].astype('float32')
            for i in range(len(A['src']))}
    Ps, Ys, Ms, Ss, ys, sel_ok = [], [], [], [], [], []
    for r in split_recs:
        ref = REF[r['subject']]
        cm = V4.core_mask(r['kps'], ref, r['action'])
        n = len(r['kps'])
        for e in range(4, n, 5):
            key = (str(r['file']), e)
            if cm[e] and (r['subject'], r['action']) in multi and key in amap:
                cand = multi[(r['subject'], r['action'])].reshape(len(multi[(r['subject'], r['action'])]), -1)
                pa = amap[key].reshape(-1)
                d = ((cand - pa[None]) ** 2).sum(1)
                j = int(d.argmin())
                if mode == 'argmin':
                    P = cand[j].reshape(15, 2)
                elif mode == 'soft':
                    w = np.exp(-(d - d.min()) / (2 * sigma * sigma))
                    w = w / w.sum()
                    P = (w[:, None] * cand).sum(0).reshape(15, 2)
                # oracle best subtemplate for hit analysis
                d_true = ((cand - r['kps'][e].reshape(1, -1)) ** 2).sum(1)
                sel_ok.append(int(j == int(d_true.argmin())))
            elif cm[e]:
                P = tpl.get((r['subject'], r['action']), ref)
            else:
                P = rest.get((r['subject'], r['action']), rest[(r['subject'], 'stand')])
            Ps.append(P); Ys.append(r['kps'][e]); Ms.append(r['label_mask'][e])
            Ss.append(r['subject']); ys.append(r['action'])
    P = np.stack(Ps).astype('float32'); Y = np.stack(Ys).astype('float32')
    M_ = np.stack(Ms); S = np.array(Ss); y = np.array(ys)
    rr = M.eval_combined(P, Y, M_, S, REF)
    return rr, float(np.mean(sel_ok)) if sel_ok else float('nan')


for split_name, split_recs, tr_recs, a_path in (
        ('val', val, train, RES + r'\preds_val_A_group.npz'),
        ('test', test, train + val, RES + r'\wiflow_ax210_new_file_boneonly\preds_test.npz')):
    tpl = V4.core_templates_from(tr_recs, REF)
    rest = V4.rest_templates_from(tr_recs, REF)
    print('=== %s ===' % split_name)
    for K in (1, 2, 3, 4):
        if K == 1:
            multi = {k: v[None] for k, v in tpl.items() if k[1] != 'stand'}
        else:
            multi = build_multi(tr_recs, K)
        for mode, sigma in (('argmin', 0.0), ('soft', 0.03), ('soft', 0.06)):
            if K == 1 and mode != 'argmin':
                continue
            rr, acc = evaluate(split_recs, tpl, rest, multi, a_path, mode, sigma)
            print('K=%d %-6s sig=%.2f PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f sel_ok %.2f' % (
                K, mode, sigma, rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3'], acc))
