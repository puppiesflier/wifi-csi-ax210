"""Setting 1 v10 细粒度动作纠错 CV: 抬手类 (left_lift/right_lift/both_lift) 专用分类器.

动机: 91 文件 CV 中 pooled p12 对抬手类混淆 (left_lift 3/6, both_lift 4/6);
val 上 right_lift 被误判 left_lift; test 上 left_lift→right_lift、both_lift→left_turn.
本脚本在 91 文件的抬手文件上做 3 折实例 CV (不含 test):
    特征: base20 (受试者内标准化)
    训练: 只用抬手类文件, 3 类 (left_lift/right_lift/both_lift), 窗口级 CE, 类别均衡, 3 seeds
    评估: 文件级 (平滑 p 均值 argmax) 准确率 + 混淆矩阵, 与 pooled p12 基线对照.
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
LIFT = ['both_lift', 'left_lift', 'right_lift']


def main():
    torch.set_num_threads(8)
    recs = T.load_records(NEW)
    train, val, test = T.split_file_level(recs, seed=42)
    trva = [r for r in recs if r['file'] in set(x['file'] for x in train + val)]
    lift_items = []
    all_items = []
    for r in trva:
        F, es = ACV.feats_file(r)
        it = dict(f=r['file'], s=r['subject'], y=r['action'], es=es,
                  inst=int(re.search(r'_?(\d)\.npz$', r['file']).group(1)),
                  base=F['base20'].astype('float32'))
        all_items.append(it)
        if r['action'] in LIFT:
            lift_items.append(it)
    print('lift files', len(lift_items), flush=True)
    c2i = {a: i for i, a in enumerate(LIFT)}
    prob = {}
    for fold in (1, 2, 3):
        tr = [it for it in lift_items if it['inst'] != fold]
        te = [it for it in lift_items if it['inst'] == fold]
        stats = {}
        for sj in (1, 2, 3):
            Xsj = np.concatenate([it['base'] for it in all_items
                                  if it['inst'] != fold and it['s'] == sj], 0)
            stats[sj] = (Xsj.mean(0), np.maximum(Xsj.std(0), 1e-6))
        Xtr = np.concatenate([((it['base'] - stats[it['s']][0]) / stats[it['s']][1]).astype('float32')
                              for it in tr], 0)
        ytr = np.concatenate([np.full(len(it['es']), c2i[it['y']]) for it in tr])
        ccnt = np.bincount(ytr, minlength=3).astype('float64')
        sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
        clfs = [ACV.fit_ce(Xtr, ytr, 3, sw, seed=s, epochs=40) for s in (0, 1, 2)]
        with torch.no_grad():
            for it in te:
                mu, sd = stats[it['s']]
                Xe = ((it['base'] - mu) / sd).astype('float32')
                p = np.mean([torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy() for clf in clfs], 0)
                prob[it['f']] = ACV.smooth_box(p, 21).astype('float32')
        print('  fold %d done (train %d, test %d)' % (fold, len(tr), len(te)), flush=True)
    ok = 0; cnt = {}
    for it in lift_items:
        pr = LIFT[int(prob[it['f']].mean(0).argmax())]
        cnt.setdefault(it['y'], {}).setdefault(pr, 0)
        cnt[it['y']][pr] += 1
        ok += int(pr == it['y'])
    print('lift 专用分类器 91 文件 CV: %.3f (%d/%d)' % (ok / len(lift_items), ok, len(lift_items)))
    for a in LIFT:
        print('  %-12s %s' % (a, cnt.get(a, {})))
    # 对照 pooled p12 基线 (cv2 保存)
    z = np.load(osp.join(RES, 'setting1_v10_action_cv_base20.npz'), allow_pickle=True)
    classes = sorted(['bend', 'both_lift', 'front_walk', 'left_and_right_walk', 'left_lift',
                      'left_turn', 'lie', 'right_lift', 'right_turn', 'sit', 'squat', 'stand'])
    okb = 0; cntb = {}
    for it in lift_items:
        pr = classes[int(z[it['f']].mean(0).argmax())]
        cntb.setdefault(it['y'], {}).setdefault(pr, 0)
        cntb[it['y']][pr] += 1
        okb += int(pr == it['y'])
    print('pooled p12 基线: %.3f (%d/%d)' % (okb / len(lift_items), okb, len(lift_items)))
    for a in LIFT:
        print('  %-12s %s' % (a, cntb.get(a, {})))


if __name__ == '__main__':
    main()
