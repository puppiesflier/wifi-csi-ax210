"""Setting 1 v10: 合并训练活跃头 (受试者内标准化 + df_z_rank + 40 帧特征), 产出 val/test 概率.

依据 91 文件 3 折实例 CV (setting1_v10_active_cv.log):
    per_dfzr        0.7903 (动作文件 0.7817)
    pool_dfzr       0.8000 (0.7965)
    pool_dfzr_ctx   0.8065 (0.8016)
    pool_dfzr_b40   0.8173 (0.8115)   <- 当前最优
    pool_dfzr_all   (见日志)
用法:
    python exp_setting1_v10_active.py --stage val
    python exp_setting1_v10_active.py --stage test
    python exp_setting1_v10_active.py --stage both
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
TOKENS = ['base', 'df', 'z', 'rank', 'b40']


def file_blocks_v10(r):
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
    X = np.concatenate([base, df, z, rank, b40], 1).astype('float32')
    return X, es


def collect(recs, REF):
    items = []
    for r in recs:
        X, es = file_blocks_v10(r)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        items.append(dict(file=r['file'], subject=r['subject'], action=r['action'],
                          es=es, X=X, core=cm[es]))
    return items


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


def predict(clf, X):
    with torch.no_grad():
        return torch.sigmoid(clf(torch.from_numpy(X)).squeeze(1)).numpy()


def run_stage(tr_recs, ev_recs, REF, out_path, seeds):
    TR = collect(tr_recs, REF); EV = collect(ev_recs, REF)
    # 训练集: 每受试者标准化后合并
    stats = {}; Xtr_list = []; ytr_list = []; ftr_list = []
    for sj in (1, 2, 3):
        ids = [it for it in TR if it['subject'] == sj]
        if not ids:
            continue
        Xsj = np.concatenate([it['X'] for it in ids], 0)
        mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
        stats[sj] = (mu, sd)
        for it in ids:
            Xtr_list.append(((it['X'] - mu) / sd).astype('float32'))
            ytr_list.append(it['core'].astype('float32'))
            ftr_list.append(np.full(len(it['es']), it['file'], dtype=object))
    Xtr = np.concatenate(Xtr_list); ytr = np.concatenate(ytr_list)
    ftr = np.concatenate(ftr_list)
    cnt = {fh: int((ftr == fh).sum()) for fh in np.unique(ftr)}
    sw = np.array([1.0 / cnt[fh] for fh in ftr], dtype='float32'); sw /= sw.mean()
    print('pooled train windows %d dim %d' % (len(Xtr), Xtr.shape[1]), flush=True)
    clfs = [fit_bce(Xtr, ytr, sw, seed=s, epochs=40) for s in seeds]
    # 评估窗口
    f_all = np.concatenate([np.full(len(it['es']), it['file'], dtype=object) for it in EV])
    e_all = np.concatenate([it['es'] for it in EV])
    s_all = np.concatenate([np.full(len(it['es']), it['subject']) for it in EV])
    y_all = np.concatenate([np.full(len(it['es']), it['action'], dtype=object) for it in EV])
    out = dict(f=f_all, e=e_all, s=s_all, y=y_all)
    for sj in (1, 2, 3):
        ids = [it for it in EV if it['subject'] == sj]
        if not ids:
            continue
        mu, sd = stats[sj]
        Xe = np.concatenate([((it['X'] - mu) / sd).astype('float32') for it in ids], 0)
        pa = np.mean([predict(clf, Xe) for clf in clfs], 0).astype('float32')
        out['pa_%d' % sj] = pa
        print('  subj%d eval windows %d mean pa %.3f' % (sj, len(pa), float(pa.mean())), flush=True)
    np.savez_compressed(out_path, **out)
    print('saved', out_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='both', choices=['val', 'test', 'both'])
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    seeds = tuple(int(x) for x in args.seeds.split(','))
    if args.stage in ('val', 'both'):
        run_stage(train, val, REF, osp.join(RES, 'setting1_v10_val_probs.npz'), seeds)
    if args.stage in ('test', 'both'):
        run_stage(train + val, test, REF, osp.join(RES, 'setting1_v10_test_probs.npz'), seeds)


if __name__ == '__main__':
    main()
