"""离线诊断: v7_active_val_*.npy 变体概率的简单平均/秩平均 AUROC."""
import os
import os.path as osp

import numpy as np

RES = r'D:\WiFi-CSI\results'


def rank01(x):
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x)); r[o] = np.arange(len(x)) / max(len(x) - 1, 1)
    return r


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    z = np.load(osp.join(RES, 'setting1_v4_val_probs.npz'), allow_pickle=True)
    y_all = z['actv'].astype(bool); s5 = (z['e'] % 5 == 4)
    files = sorted(f for f in os.listdir(RES) if f.startswith('v7_active_val_'))
    print(files)
    P = {}
    for fn in files:
        p = np.load(osp.join(RES, fn))
        if len(p) != len(y_all):
            print('skip len', fn, len(p), len(y_all)); continue
        P[fn.replace('v7_active_val_', '').replace('.npy', '')] = p
    for k, p in P.items():
        print('%-20s raw %.4f sel5 %.4f' % (k, auroc(p, y_all), auroc(p[s5], y_all[s5])))
    keys = ['df', 'df_z', 'df_z_eng' if 'df_z_eng' in P else 'df_eng']
    keys = [k for k in keys if k in P]
    if len(keys) > 1:
        for nm, arrs in (('avg', [P[k] for k in keys]),
                         ('rank', [rank01(P[k]) for k in keys])):
            a = np.mean(arrs, 0)
            print('%s %s raw %.4f sel5 %.4f' % (nm, keys, auroc(a, y_all), auroc(a[s5], y_all[s5])))


if __name__ == '__main__':
    main()
