"""Setting 1 v10 活跃头 CV: 合并训练 + 上下文/多尺度特征 (91 文件 3 折实例 CV, 不含 test).

基线 (v8): 每受试者单独训练, df_z_rank (2304) -> AUROC .7903 (动作文件 .7817, left_lift .571).
本脚本比较:
    per_dfzr        : 每受试者 df_z_rank (复现 v8)
    pool_dfzr       : 3 受试者合并 (受试者内标准化), df_z_rank
    pool_dfzr_ctx   : + 文件内 ±10 窗上下文均值 (base 的滑窗均值)
    pool_dfzr_b40   : + 40 帧窗口特征
    pool_dfzr_all   : + ctx + b40
"""
import os.path as osp
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v8_active_cv as A8   # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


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
    # 上下文均值 (±10 窗)
    cs = np.concatenate([np.zeros((1, base.shape[1]), base.dtype), np.cumsum(base, 0)], 0)
    ctx = np.empty_like(base)
    for i in range(len(base)):
        lo = max(0, i - 10); hi = min(len(base), i + 11)
        ctx[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return dict(base=base, df=df, z=z, rank=rank, ctx=ctx, b40=b40), es


def collect(recs, REF):
    items = []
    for r in recs:
        B, es = file_blocks_v10(r)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        items.append(dict(file=r['file'], subject=r['subject'], action=r['action'],
                          es=es, B=B, core=cm[es]))
    return items


def run_variant(cache, tokens, label, pooled=True):
    Xs, ys, fs, es_all, ss, cores = [], [], [], [], [], []
    for it in cache:
        Xs.append(np.concatenate([it['B'][t] for t in tokens], 1).astype('float32'))
        n = len(it['es']); ys.append(np.full(n, it['action'], dtype=object))
        fs.append(np.full(n, it['file'], dtype=object)); es_all.append(it['es'])
        ss.append(np.full(n, it['subject'])); cores.append(it['core'])
    X = np.concatenate(Xs); y = np.concatenate(ys); f = np.concatenate(fs)
    e = np.concatenate(es_all); s = np.concatenate(ss); core = np.concatenate(cores)
    inst = np.array([int(re.search(r'_?(\d)\.npz$', str(x)).group(1)) for x in f])
    pa = np.full(len(X), np.nan)
    for fold in (1, 2, 3):
        if pooled:
            # 每受试者训练折标准化
            stats = {}
            for sj in (1, 2, 3):
                tr_s = (inst != fold) & (s == sj)
                mu = X[tr_s].mean(0); sd = np.maximum(X[tr_s].std(0), 1e-6)
                stats[sj] = (mu, sd)
            tr = (inst != fold)
            Xtr = np.empty((int(tr.sum()), X.shape[1]), dtype='float32')
            for sj in (1, 2, 3):
                m = tr & (s == sj); mu, sd = stats[sj]
                Xtr[m[tr]] = ((X[m] - mu) / sd).astype('float32')
            cnt = {fh: int((f[tr] == fh).sum()) for fh in np.unique(f[tr])}
            sw = np.array([1.0 / cnt[fh] for fh in f[tr]], dtype='float32')
            sw = sw / sw.mean()
            clf = A8.fit_bce(Xtr, core[tr].astype(int), seed=0, epochs=40, sw=sw)
            te = (inst == fold)
            for sj in (1, 2, 3):
                m = te & (s == sj)
                if m.sum() == 0:
                    continue
                mu, sd = stats[sj]
                Xte = ((X[m] - mu) / sd).astype('float32')
                pa[m] = A8.predict(clf, Xte)
        else:
            for sj in (1, 2, 3):
                tr = (inst != fold) & (s == sj)
                te = (inst == fold) & (s == sj)
                if te.sum() == 0 or tr.sum() == 0:
                    continue
                mu = X[tr].mean(0); sd = np.maximum(X[tr].std(0), 1e-6)
                Xtr = ((X[tr] - mu) / sd).astype('float32')
                Xte = ((X[te] - mu) / sd).astype('float32')
                cnt = {fh: int((f[tr] == fh).sum()) for fh in np.unique(f[tr])}
                sw = np.array([1.0 / cnt[fh] for fh in f[tr]], dtype='float32')
                sw = sw / sw.mean()
                clf = A8.fit_bce(Xtr, core[tr].astype(int), seed=0, epochs=40, sw=sw)
                pa[te] = A8.predict(clf, Xte)
        print('    %s fold%d done' % (label, fold), flush=True)
    assert np.isfinite(pa).all()
    pg = np.empty_like(pa)
    for fh in np.unique(f):
        ii = np.flatnonzero(f == fh)
        pg[ii] = A8.smooth_gauss(pa[ii], f[ii], e[ii], 31)
    sel5 = (e % 5 == 4)
    nf = np.array([yy != 'stand' for yy in y])
    row = '%-16s D=%4d | raw %.4f gauss31 %.4f sel5 %.4f | 动作文件 %.4f' % (
        label, X.shape[1], A8.auroc(pa, core), A8.auroc(pg, core),
        A8.auroc(pg[sel5], core[sel5]), A8.auroc(pg[nf], core[nf]))
    print(row, flush=True)
    per = []
    for a in sorted(set(y.tolist())):
        m = y == a
        if core[m].sum() in (0, m.sum()):
            per.append('%s:--' % a[:10])
        else:
            per.append('%s:%.3f' % (a[:10], A8.auroc(pg[m], core[m])))
    print('    per-action: ' + ' '.join(per), flush=True)
    return row, per, pa, pg


def main():
    torch.set_num_threads(4)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    cache = collect(train + val, REF)
    print('cached %d files' % len(cache), flush=True)
    variants = [
        ('per_dfzr', ['base', 'df', 'z', 'rank'], False),
        ('pool_dfzr', ['base', 'df', 'z', 'rank'], True),
        ('pool_dfzr_ctx', ['base', 'df', 'z', 'rank', 'ctx'], True),
        ('pool_dfzr_b40', ['base', 'df', 'z', 'rank', 'b40'], True),
        ('pool_dfzr_all', ['base', 'df', 'z', 'rank', 'ctx', 'b40'], True),
    ]
    lines = []
    for label, tokens, pooled in variants:
        r, per, _, _ = run_variant(cache, tokens, label, pooled)
        lines.append(r + '\n    ' + ' '.join(per))
    with open(osp.join(RES, 'setting1_v10_active_cv.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
