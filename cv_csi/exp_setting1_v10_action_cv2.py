"""Setting 1 v10 动作分类 CV 第二轮: 文件内中心化特征 (去除文件级基线差异).

动机: walk/turn 混淆可能与文件级增益/基线差异有关; 试文件内中心化/文件内 z-score.
变体:
    base20       : 基线 (91 文件 CV 0.738)
    fc           : [base20, base20 - 文件内中位数] (1152)
    fc_only      : base20 - 文件内中位数 (576)
    filez        : base20 按文件自身 mean/std 标准化 (576)
    fc_z         : [base20, delta, 文件内 robust z] (1728)
"""
import os.path as osp
import re
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    torch.set_num_threads(8)
    recs = T.load_records(NEW)
    train, val, test = T.split_file_level(recs, seed=42)
    trva = [r for r in recs if r['file'] in set(x['file'] for x in train + val)]
    items = []
    for r in trva:
        F, es = ACV.feats_file(r)
        b = F['base20']
        med = np.median(b, 0)
        mad = np.maximum(np.median(np.abs(b - med), 0) * 1.4826, 1e-3)
        dz = np.clip((b - med) / mad, -10, 10).astype('float32')
        fz = ((b - b.mean(0)) / np.maximum(b.std(0), 1e-6)).astype('float32')
        items.append(dict(f=r['file'], s=r['subject'], y=r['action'], es=es,
                          inst=int(re.search(r'_?(\d)\.npz$', r['file']).group(1)),
                          B=dict(base=b.astype('float32'), fc=(b - med).astype('float32'),
                                 fc_only=(b - med).astype('float32'),
                                 filez=fz,
                                 fc_z=np.concatenate([b, b - med, dz], 1).astype('float32'))))
    classes = sorted(set(it['y'] for it in items))
    c2i = {a: i for i, a in enumerate(classes)}
    print('classes', len(classes), 'files', len(items), flush=True)

    variants = {
        'base20': lambda B: B['base'],
        'fc': lambda B: np.concatenate([B['base'], B['fc']], 1),
        'fc_only': lambda B: B['fc_only'],
        'filez': lambda B: B['filez'],
        'fc_z': lambda B: B['fc_z'],
    }
    lines = []

    def lg(x=''):
        print(x); lines.append(x)

    for nm, fn in variants.items():
        win_prob = {}
        for fold in (1, 2, 3):
            tr = [it for it in items if it['inst'] != fold]
            te = [it for it in items if it['inst'] == fold]
            stats = {}; Xs_list = []; ys_list = []
            for sj in (1, 2, 3):
                ids = [it for it in tr if it['s'] == sj]
                Xsj = np.concatenate([fn(it['B']) for it in ids], 0)
                mu = Xsj.mean(0); sd = np.maximum(Xsj.std(0), 1e-6)
                stats[sj] = (mu, sd)
                for it in ids:
                    Xs_list.append(((fn(it['B']) - mu) / sd).astype('float32'))
                    ys_list.append(np.full(len(it['es']), c2i[it['y']]))
            Xtr = np.concatenate(Xs_list); ytr = np.concatenate(ys_list)
            ccnt = np.bincount(ytr, minlength=len(classes)).astype('float64')
            sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
            clf = ACV.fit_ce(Xtr, ytr, len(classes), sw, seed=0, epochs=40)
            with torch.no_grad():
                for it in te:
                    mu, sd = stats[it['s']]
                    Xe = ((fn(it['B']) - mu) / sd).astype('float32')
                    p = torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy()
                    win_prob[it['f']] = ACV.smooth_box(p, 21).astype('float32')
            print('  %s fold %d done' % (nm, fold), flush=True)
        accs = []; per = {}
        for it in items:
            if it['y'] == 'stand':
                continue
            pr = classes[int(win_prob[it['f']].mean(0).argmax())]
            accs.append(pr == it['y']); per.setdefault(it['y'], []).append(pr)
        lg('%-10s file-acc %.3f' % (nm, np.mean(accs)))
        for a in ('left_and_right_walk', 'front_walk', 'left_turn', 'right_turn',
                  'left_lift', 'right_lift', 'both_lift', 'lie', 'squat', 'sit'):
            lst = per.get(a, [])
            cnt = {}
            for p in lst:
                cnt[p] = cnt.get(p, 0) + 1
            lg('    %-20s %.2f (%d/%d) %s' % (
                a, sum(1 for g, p in zip([a] * len(lst), lst) if g == p) / len(lst),
                sum(1 for p in lst if p == a), len(lst), cnt))
        np.savez_compressed(osp.join(RES, 'setting1_v10_action_cv_%s.npz' % nm), **win_prob)
    with open(osp.join(RES, 'setting1_v10_action_cv2.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
