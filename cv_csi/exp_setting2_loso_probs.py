"""Setting 2 (LOSO 跨人) 概率训练: 3 折留一受试者.

每折: 2 个源受试者 (72 文件) 训练 pooled p12 + 合并活跃头; 目标受试者 (36 文件) 预测.
归一化方案 (stand-refit, 源/目标一致):
    源受试者: 用各自 stand 文件窗口特征统计 (mean/std) 标准化
    目标 C1 自校准: 用目标 stand 文件统计标准化 (无标签, 站定几秒)
    目标 C0 纯跨人: 用源受试者 stand 统计的平均 (不用任何目标数据)
    目标 C1all (诊断上界): 用目标全部 36 文件统计标准化
特征:
    p12: base20 (576)
    active: base20 + df + z + rank + b40 (2880, 同 v10 活跃头)
产物:
    results/setting2_loso_fold{t}.npz   (f,e,y,s, p12/pa × {c0,c1,c1all}, acts12)
    results/setting2_loso_models_fold{t}.pt (state_dicts + stats)
日志: results/setting2_loso_probs.log
"""
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
CLASSES = sorted(['bend', 'both_lift', 'front_walk', 'left_and_right_walk', 'left_lift',
                  'left_turn', 'lie', 'right_lift', 'right_turn', 'sit', 'squat', 'stand'])


def feats_file(r):
    """返回 base20 (n,576), active (n,2880), es."""
    amp = np.abs(r['csi']).astype('float32')
    n = len(amp); es = np.arange(19, n)
    F20 = []; F40 = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F20.append(np.concatenate([seg.mean(0), seg.std(0),
                                   np.abs(np.diff(seg, axis=0)).mean(0)]))
        seg4 = amp[max(0, e - 39):e + 1]
        F40.append(np.concatenate([seg4.mean(0), seg4.std(0),
                                   np.abs(np.diff(seg4, axis=0)).mean(0)]))
    base = np.stack(F20).astype('float32')
    b40 = np.stack(F40).astype('float32')
    med = np.median(base, 0)
    sd = np.maximum(np.median(np.abs(base - med), 0) * 1.4826, 1e-3)
    z = np.clip((base - med) / sd, -10, 10).astype('float32')
    df = (base - med).astype('float32')
    order = np.argsort(base, axis=0)
    rk = np.empty_like(base)
    ranks = np.linspace(0, 1, len(base)).astype('float32')
    for d in range(base.shape[1]):
        rk[order[:, d], d] = ranks
    rank = (rk - 0.5).astype('float32')
    act = np.concatenate([base, df, z, rank, b40], 1).astype('float32')
    return base, act, es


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


def fit_bce(Xtr, ytr, sw, seed=0, epochs=40, hidden=(256, 64), dropout=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]; layers = []
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        d = h
    layers += [torch.nn.Linear(d, 1)]
    clf = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr.astype('float32'))
    yt = torch.from_numpy(ytr.astype('float32'))
    swt = torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logit = clf(Xt[b]).squeeze(1)
            l = F.binary_cross_entropy_with_logits(logit, yt[b], reduction='none')
            loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict_p12(clfs, X):
    with torch.no_grad():
        return np.mean([torch.softmax(c(torch.from_numpy(X.astype('float32'))), 1).numpy()
                        for c in clfs], 0)


def predict_pa(clfs, X):
    with torch.no_grad():
        return np.mean([torch.sigmoid(c(torch.from_numpy(X.astype('float32'))).squeeze(1)).numpy()
                        for c in clfs], 0)


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    print('computing features for %d files...' % len(recs), flush=True)
    B20, ACT, ES = {}, {}, {}
    for r in recs:
        b, a, es = feats_file(r)
        B20[r['file']] = b; ACT[r['file']] = a; ES[r['file']] = es
    print('features done', flush=True)

    def stand_stats(D):
        st = {}
        for sj in (1, 2, 3):
            X = np.concatenate([D[r['file']] for r in recs
                                if r['subject'] == sj and r['action'] == 'stand'], 0)
            st[sj] = (X.mean(0), np.maximum(X.std(0), 1e-6))
        return st

    def all_stats(D):
        st = {}
        for sj in (1, 2, 3):
            X = np.concatenate([D[r['file']] for r in recs if r['subject'] == sj], 0)
            st[sj] = (X.mean(0), np.maximum(X.std(0), 1e-6))
        return st

    st_b_stand = stand_stats(B20); st_a_stand = stand_stats(ACT)
    st_b_all = all_stats(B20); st_a_all = all_stats(ACT)
    c2i = {a: i for i, a in enumerate(CLASSES)}
    log = []

    def lg(x=''):
        print(x, flush=True); log.append(x)

    for t in (1, 2, 3):
        src = [r for r in recs if r['subject'] != t]
        tgt = [r for r in recs if r['subject'] == t]
        src_sj = [s for s in (1, 2, 3) if s != t]

        # ---- p12 训练 (源受试者各自 stand 统计标准化) ----
        Xs, ys = [], []
        for r in src:
            mu, sd = st_b_stand[r['subject']]
            Xs.append(((B20[r['file']] - mu) / sd).astype('float32'))
            ys.append(np.full(len(ES[r['file']]), c2i[r['action']]))
        Xtr = np.concatenate(Xs); ytr = np.concatenate(ys)
        ccnt = np.bincount(ytr, minlength=len(CLASSES)).astype('float64')
        sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
        p12_clfs = [fit_ce(Xtr, ytr, len(CLASSES), sw, seed=s, epochs=40) for s in (0, 1, 2)]
        lg('fold%d p12 trained: %d windows' % (t, len(Xtr)))

        # ---- active 训练 (源受试者各自 stand 统计标准化, 文件均衡) ----
        Xs, ys, fs = [], [], []
        for r in src:
            mu, sd = st_a_stand[r['subject']]
            Xs.append(((ACT[r['file']] - mu) / sd).astype('float32'))
            cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
            ys.append(cm[ES[r['file']]].astype('float32'))
            fs.append(np.full(len(ES[r['file']]), r['file'], dtype=object))
        Xtr = np.concatenate(Xs); ytr = np.concatenate(ys); ftr = np.concatenate(fs)
        cnt = {fh: int((ftr == fh).sum()) for fh in np.unique(ftr)}
        sw = np.array([1.0 / cnt[fh] for fh in ftr], dtype='float32'); sw /= sw.mean()
        act_clfs = [fit_bce(Xtr, ytr, sw, seed=s, epochs=40) for s in (0, 1, 2)]
        lg('fold%d active trained: %d windows' % (t, len(Xtr)))

        # ---- 目标受试者预测 (3 种标准化) ----
        f_all = np.concatenate([np.full(len(ES[r['file']]), r['file'], dtype=object) for r in tgt])
        e_all = np.concatenate([ES[r['file']] for r in tgt])
        s_all = np.concatenate([np.full(len(ES[r['file']]), r['subject']) for r in tgt])
        y_all = np.concatenate([np.full(len(ES[r['file']]), r['action'], dtype=object) for r in tgt])
        out = dict(f=f_all, e=e_all, s=s_all, y=y_all, acts12=np.array(CLASSES))
        # 三种统计: c0=源平均 stand, c1=目标 stand, c1all=目标全部文件
        mu0_b = np.mean([st_b_stand[s][0] for s in src_sj], 0)
        sd0_b = np.mean([st_b_stand[s][1] for s in src_sj], 0)
        mu0_a = np.mean([st_a_stand[s][0] for s in src_sj], 0)
        sd0_a = np.mean([st_a_stand[s][1] for s in src_sj], 0)
        stat_sets = {
            'c0': (mu0_b, sd0_b, mu0_a, sd0_a),
            'c1': (st_b_stand[t][0], st_b_stand[t][1], st_a_stand[t][0], st_a_stand[t][1]),
            'c1all': (st_b_all[t][0], st_b_all[t][1], st_a_all[t][0], st_a_all[t][1]),
        }
        # 目标核心帧标签 (仅诊断用)
        core_all = []
        for r in tgt:
            cm = V4.core_mask(r['kps'], REF[t], r['action'])
            core_all.append(cm[ES[r['file']]].astype('float32'))
        core_all = np.concatenate(core_all)
        for nm, (mub, sdb, mua, sda) in stat_sets.items():
            Xb = np.concatenate([((B20[r['file']] - mub) / sdb).astype('float32') for r in tgt], 0)
            Xa = np.concatenate([((ACT[r['file']] - mua) / sda).astype('float32') for r in tgt], 0)
            out['p12_%s' % nm] = predict_p12(p12_clfs, Xb).astype('float32')
            out['pa_%s' % nm] = predict_pa(act_clfs, Xa).astype('float32')
            # 诊断: 文件级动作 acc + 活跃 AUROC (用 box21 平滑)
            p12 = out['p12_%s' % nm]; pa = out['pa_%s' % nm]
            ok = []
            for fh in np.unique(f_all):
                ii = np.flatnonzero(f_all == fh)
                gt = str(y_all[ii[0]])
                if gt == 'stand':
                    continue
                ps = ACV.smooth_box(p12[ii], 21)
                ok.append(str(CLASSES[int(ps.mean(0).argmax())]) == gt)
            pa_s = np.empty_like(pa)
            for fh in np.unique(f_all):
                ii = np.flatnonzero(f_all == fh)
                pa_s[ii] = ACV.smooth_box(pa[ii][:, None], 21)[:, 0]
            au = auroc(pa_s, core_all)
            lg('  fold%d %-5s | 目标动作文件 acc %.3f | 活跃 AUROC %.4f | mean pa %.3f' % (
                t, nm, np.mean(ok), au, float(pa.mean())))
        np.savez_compressed(osp.join(RES, 'setting2_loso_fold%d.npz' % t), **out)
        torch.save(dict(p12=[c.state_dict() for c in p12_clfs],
                        act=[c.state_dict() for c in act_clfs],
                        st_b_stand={k: (v[0], v[1]) for k, v in st_b_stand.items()},
                        st_a_stand={k: (v[0], v[1]) for k, v in st_a_stand.items()}),
                   osp.join(RES, 'setting2_loso_models_fold%d.pt' % t))
        lg('fold%d saved' % t)
    with open(osp.join(RES, 'setting2_loso_probs.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
