"""Setting 1 v7 动作分类特征/训练对比: 3 折文件实例交叉验证 (train+val 91 文件内).

按 "文件序号实例" (文件名末尾数字 1/2/3) 分 3 折, 每折用同受试者其余文件训练,
测试该折文件 -> 91 文件全部被留出评估一次, 可看 walk 类动作误判.
对比: base20 / df_z / 40帧窗 / 频谱特征 / 类别均衡权重 / p11(核心帧) vs p12(全部窗).
"""
import os.path as osp
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def file_blocks(r):
    amp = np.abs(r['csi']).astype('float32')
    Tn = len(amp)
    es = np.arange(19, Tn)
    F20 = []; F40 = []; SP = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F20.append(np.concatenate([seg.mean(0), seg.std(0),
                                   np.abs(np.diff(seg, axis=0)).mean(0)]))
        lo = max(0, e - 39)
        seg4 = amp[lo:e + 1]
        F40.append(np.concatenate([seg4.mean(0), seg4.std(0),
                                   np.abs(np.diff(seg4, axis=0)).mean(0)]))
        # 40 帧窗频谱 (48 组 x 5 频带, 带宽能量占比 log)
        x = seg4 - seg4.mean(0)
        if len(x) < 8:
            SP.append(np.zeros(240, dtype='float32')); continue
        w = np.hanning(len(x))[:, None]
        P = np.abs(np.fft.rfft(x * w, axis=0)) ** 2
        fr = np.fft.rfftfreq(len(x), d=1 / 20.0)
        tot = P[(fr >= 0.2) & (fr < 8.0)].sum(0) + 1e-9
        bs = []
        for a, b in ((0.2, 0.6), (0.6, 1.2), (1.2, 2.2), (2.2, 4.0), (4.0, 8.0)):
            m = (fr >= a) & (fr < b)
            bs.append(np.log(P[m].sum(0) / tot + 1e-6))
        bs = np.stack(bs, 0)                       # (5,192)
        # 按 4 个子载波分组取均值 -> (5,48) -> 240
        bs = bs.reshape(5, 48, 4).mean(-1).reshape(240)
        SP.append(bs.astype('float32'))
    F20 = np.stack(F20).astype('float32')
    F40 = np.stack(F40).astype('float32')
    SP = np.stack(SP).astype('float32')
    med = np.median(F20, axis=0)
    sd = np.maximum(np.median(np.abs(F20 - med[None]), axis=0) * 1.4826, 1e-3)
    Z = np.clip((F20 - med[None]) / sd[None], -10, 10)
    DF = F20 - med[None]
    return dict(base20=F20, base40=F40, spec=SP, z=Z, df=DF), es


def build_cache(recs):
    cache = []
    for r in recs:
        B, es = file_blocks(r)
        cm = V4.core_mask(r['kps'], M.REF[r['subject']], r['action'])
        cache.append(dict(B=B, es=es, y=r['action'], f=r['file'],
                          s=r['subject'], core=cm[es]))
    return cache


def build_dataset(cache, blocks_sel):
    Xs, ys, fs, es_all, ss, cores = [], [], [], [], [], []
    for it in cache:
        Xf = np.concatenate([it['B'][b] for b in blocks_sel], 1).astype('float32')
        n = len(it['es'])
        Xs.append(Xf)
        ys.append(np.array([it['y']] * n))
        fs.append(np.array([it['f']] * n))
        es_all.append(it['es'])
        ss.append(np.full(n, it['s']))
        cores.append(it['core'])
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(fs),
            np.concatenate(es_all), np.concatenate(ss), np.concatenate(cores))


def fit_ce(Xtr, ytr, n_cls, seed=0, epochs=40, hidden=(256, 64), dropout=0.3, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xtr.shape[1]
    layers = []
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, n_cls)]
    clf = nn.Sequential(*layers)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()
    swt = None if sw is None else torch.from_numpy(sw.astype('float32'))
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            logits = clf(Xt[b])
            if swt is None:
                loss = F.cross_entropy(logits, yt[b])
            else:
                l = F.cross_entropy(logits, yt[b], reduction='none')
                loss = (l * swt[b]).sum() / swt[b].sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def pred_prob(clf, X):
    with torch.no_grad():
        return torch.softmax(clf(torch.from_numpy(X)), 1).numpy()


def smooth_file(prob, e, k=21):
    order = np.argsort(e)
    p = prob[order]
    n = len(p); half = k // 2
    cs = np.concatenate([np.zeros((1, p.shape[1]), p.dtype), np.cumsum(p, 0)], 0)
    o = np.empty_like(p)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        o[i] = (cs[hi] - cs[lo]) / (hi - lo)
    res = np.empty_like(prob); res[order] = o
    return res


def instance_of(fn):
    m = re.search(r'_?(\d)\.npz$', fn)
    return int(m.group(1))


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    trva = train + val
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    cache = build_cache(trva)
    log('cached %d files' % len(cache))
    configs = [
        ('base20_p11_unbal', ['base20'], 'p11', False),
        ('base20_p12_unbal', ['base20'], 'p12', False),
        ('base20_p12_bal', ['base20'], 'p12', True),
        ('df_z_p12_bal', ['base20', 'df', 'z'], 'p12', True),
        ('base40_p12_bal', ['base20', 'base40'], 'p12', True),
        ('spec_p12_bal', ['base20', 'base40', 'spec'], 'p12', True),
    ]
    for nm, blocks, head, bal in configs:
        X, y, f, e, s, core = build_dataset(cache, blocks)
        inst_map = {ff: instance_of(str(ff)) for ff in np.unique(f)}
        inst = np.array([inst_map[str(ff)] for ff in f])
        # 分折
        results = []
        for fold in (1, 2, 3):
            for sj in (1, 2, 3):
                te_m = (inst == fold) & (s == sj)
                tr_m = (inst != fold) & (s == sj)
                if te_m.sum() == 0 or tr_m.sum() == 0:
                    continue
                Xtr, ytr, ctr, ftr = X[tr_m], y[tr_m], core[tr_m], f[tr_m]
                acts12 = sorted(set(ytr.tolist()))
                a2i = {a: i for i, a in enumerate(acts12)}
                if head == 'p11':
                    acts = [a for a in acts12 if a != 'stand']
                    a2 = {a: i for i, a in enumerate(acts)}
                    m = np.array([a in a2 for a in ytr]) & ctr
                    Xt_, yt_ = Xtr[m], np.array([a2[a] for a in ytr[m]])
                    sw = None
                else:
                    acts = acts12
                    a2 = a2i
                    Xt_, yt_ = Xtr, np.array([a2i[a] for a in ytr])
                    sw = None
                    if bal:
                        cnt = {c: (yt_ == c).sum() for c in set(yt_.tolist())}
                        w = np.array([1.0 / max(cnt[c], 1) for c in yt_])
                        sw = w / w.mean()
                mu = Xt_.mean(0); sd = np.maximum(Xt_.std(0), 1e-6)
                Xn = ((Xt_ - mu) / sd).astype('float32')
                clf = fit_ce(Xn, yt_, len(acts), seed=0, epochs=40, sw=sw)
                Xe = ((X[te_m] - mu) / sd).astype('float32')
                p = pred_prob(clf, Xe)
                fe, ee = f[te_m], e[te_m]
                pred_m = np.empty(len(fe), object); pred_pw = np.empty(len(fe), object)
                for fh in np.unique(fe):
                    ii = np.flatnonzero(fe == fh)
                    ps = smooth_file(p[ii], ee[ii], 21)
                    pred_m[ii] = acts[int(ps.mean(0).argmax())]
                    pw = ps.mean(0)  # 没有 pa 权重时仅 mean (p12 已含置信)
                    pred_pw[ii] = pred_m[ii]
                results.append((fe, y[te_m], pred_m, ee, s[te_m]))
        # 汇总
        accs = []; per_act = {}
        for fe, yy, pm, ee, ss in results:
            sel = (ee % 5 == 4)
            for fh in np.unique(fe[sel]):
                m = fe[sel] == fh
                if yy[sel][m][0] == 'stand':
                    continue
                accs.append(pm[sel][m][0] == yy[sel][m][0])
                per_act.setdefault(yy[sel][m][0], []).append(
                    (str(yy[sel][m][0]), str(pm[sel][m][0])) )
        acc = float(np.mean(accs))
        log('%-20s acc(动作文件) %.3f  n=%d' % (nm, acc, len(accs)))
        for a in sorted(per_act):
            hits = sum(1 for g, p in per_act[a] if g == p)
            preds = {}
            for g, p in per_act[a]:
                preds[p] = preds.get(p, 0) + 1
            log('    %-20s acc %.2f (%d/%d) preds %s' % (
                a, hits / len(per_act[a]), hits, len(per_act[a]), preds))
    with open(osp.join(RES, 'setting1_v7_action_cv.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
