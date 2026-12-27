"""Setting 1 v10 动作分类 CV: 多尺度/时序特征探索 (91 文件 3 折实例 CV, 不含 test).

v9 pooled p12 (base20 576 维) 91 文件 CV 动作文件 acc .762 (lr_walk 5/7, lie .75).
本脚本比较特征变体:
    base20      : 20 帧 mean/std/mean|diff| (576, 基线)
    base40      : 40 帧 mean/std/mean|diff| (576, 覆盖一个步态周期)
    base20_ctx  : base20 + 文件内 ±10 窗上下文均值 (1152)
    multi       : base20 + base40 (1152)
    multi_ctx   : base20 + base40 + ctx (1728)
统一: 跨受试者合并训练, 受试者内标准化 (训练折统计), 类别均衡, 40 epoch, 3 折实例 CV.
同时保存各变体的窗口级平滑概率, 供后续文件级聚合/窗口级判定实验.
"""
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
    n = len(amp); es = np.arange(19, n)
    F20 = []; F40 = []
    for e in es:
        seg = amp[e - 19:e + 1]
        F20.append(np.concatenate([seg.mean(0), seg.std(0),
                                   np.abs(np.diff(seg, axis=0)).mean(0)]))
        seg4 = amp[max(0, e - 39):e + 1]
        F40.append(np.concatenate([seg4.mean(0), seg4.std(0),
                                   np.abs(np.diff(seg4, axis=0)).mean(0)]))
    B20 = np.stack(F20).astype('float32')
    B40 = np.stack(F40).astype('float32')
    # 文件内 ±10 窗上下文均值 (窗口序列)
    cs = np.concatenate([np.zeros((1, B20.shape[1]), B20.dtype), np.cumsum(B20, 0)], 0)
    ctx = np.empty_like(B20)
    for i in range(len(B20)):
        lo = max(0, i - 10); hi = min(len(B20), i + 11)
        ctx[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return dict(base20=B20, base40=B40, ctx=ctx), es


def smooth_box(p, k=21):
    n = len(p); half = k // 2
    cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
    o = np.empty_like(p)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        o[i] = (cs[hi] - cs[lo]) / (hi - lo)
    return o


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


def main():
    torch.set_num_threads(4)
    recs = T.load_records(NEW)
    train, val, test = T.split_file_level(recs, seed=42)
    trva = [r for r in recs if r['file'] in set(x['file'] for x in train + val)]
    items = []
    for r in trva:
        F, es = feats_file(r)
        items.append(dict(f=r['file'], s=r['subject'], y=r['action'], es=es, F=F,
                          inst=int(re.search(r'_?(\d)\.npz$', r['file']).group(1))))
    classes = sorted(set(it['y'] for it in items))
    c2i = {a: i for i, a in enumerate(classes)}
    print('classes', len(classes), 'files', len(items), flush=True)

    variants = {
        'base20': lambda F: F['base20'],
        'base40': lambda F: F['base40'],
        'base20_ctx': lambda F: np.concatenate([F['base20'], F['ctx']], 1),
        'multi': lambda F: np.concatenate([F['base20'], F['base40']], 1),
        'multi_ctx': lambda F: np.concatenate([F['base20'], F['base40'], F['ctx']], 1),
    }
    log = []

    def lg(x=''):
        print(x); log.append(x)

    for nm, fn in variants.items():
        win_prob = {}
        for fold in (1, 2, 3):
            tr = [it for it in items if it['inst'] != fold]
            te = [it for it in items if it['inst'] == fold]
            stats = {}; Xs_list = []; ys_list = []
            for sj in (1, 2, 3):
                ids = [it for it in tr if it['s'] == sj]
                Xsj = np.concatenate([fn(it['F']) for it in ids], 0)
                mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
                stats[sj] = (mu, sd)
                for it in ids:
                    Xs_list.append(((fn(it['F']) - mu) / sd).astype('float32'))
                    ys_list.append(np.full(len(it['es']), c2i[it['y']]))
            Xtr = np.concatenate(Xs_list); ytr = np.concatenate(ys_list)
            ccnt = np.bincount(ytr, minlength=len(classes)).astype('float64')
            sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
            clf = fit_ce(Xtr, ytr, len(classes), sw, seed=0, epochs=40)
            with torch.no_grad():
                for it in te:
                    mu, sd = stats[it['s']]
                    Xe = ((fn(it['F']) - mu) / sd).astype('float32')
                    p = torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy()
                    win_prob[it['f']] = smooth_box(p, 21).astype('float32')
            print('  %s fold %d done' % (nm, fold), flush=True)

        # 文件级评估
        accs = []; per = {}
        for it in items:
            if it['y'] == 'stand':
                continue
            pr = classes[int(win_prob[it['f']].mean(0).argmax())]
            ok = pr == it['y']; accs.append(ok)
            per.setdefault(it['y'], []).append((it['y'], pr))
        row = '%-12s file-acc(动作) %.3f' % (nm, np.mean(accs))
        lg(row)
        for a in ('left_and_right_walk', 'front_walk', 'left_turn', 'right_turn',
                  'left_lift', 'right_lift', 'both_lift', 'lie', 'squat', 'sit'):
            lst = per.get(a, [])
            if not lst:
                continue
            cnt = {}
            for g, p in lst:
                cnt[p] = cnt.get(p, 0) + 1
            lg('    %-20s %.2f (%d/%d) %s' % (
                a, sum(1 for g, p in lst if g == p) / len(lst),
                sum(1 for g, p in lst if g == p), len(lst), cnt))
        np.savez_compressed(osp.join(RES, 'setting1_v10_action_cv_%s.npz' % nm),
                            **win_prob)
    with open(osp.join(RES, 'setting1_v10_action_cv.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
