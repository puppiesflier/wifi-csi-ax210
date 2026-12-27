"""测试 pa 的文件内归一化能否提升活跃 AUROC/F1 (v4 概率)."""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
import exp_setting1_v3 as V3
import exp_setting1_v4 as V4

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(NEW)
REF = T.standing_ref_poses(recs); M.REF = REF
train, val, test = T.split_file_level(recs, seed=42)
rmap = {r['file']: r for r in recs}


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label, bool)
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(len(score)) + 1
    pos = label.sum(); neg = (~label).sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def best_f1(score, label):
    best = (0, 0)
    for q in np.linspace(0.0, 1.0, 101):
        thr = np.quantile(score, q)
        pr = score > thr
        tp = (pr & label).sum(); fp = (pr & ~label).sum(); fn = (~pr & label).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(thr))
    return best


for split, pth in (('val', 'setting1_v4_val_probs.npz'), ('test', 'setting1_v4_test_probs.npz')):
    D = V3.load_probs(RES + '\\' + pth)
    n = len(D['f'])
    cm = np.zeros(n, bool)
    pa = np.zeros(n)
    for i in range(n):
        r = rmap[str(D['f'][i])]
        cm[i] = V4.core_mask(r['kps'], REF[r['subject']], r['action'])[int(D['e'][i])]
    for sj in (1, 2, 3):
        mk = np.flatnonzero(D['s'] == sj)
        if len(mk):
            pa[mk] = D['pa_%d' % sj]
    pa_s = np.zeros(n)
    z = np.zeros(n); ratio = np.zeros(n); qrank = np.zeros(n)
    for fh in np.unique(D['f']):
        ii = np.flatnonzero(D['f'] == fh)
        v = pa[ii]
        vs = V3.smooth_all(v[:, None], D['f'][ii], D['e'][ii], 9)[:, 0]
        pa_s[ii] = vs
        med = np.median(vs); sd = max(vs.std(), 1e-6)
        z[ii] = (vs - med) / sd
        ratio[ii] = vs / max(np.median(vs), 1e-4)
        order = np.argsort(np.argsort(vs))
        qrank[ii] = order / max(len(vs) - 1, 1)
    print('%s raw  AUROC %.3f F1 %.3f@%.3f' % (split, auroc(pa_s, cm), *best_f1(pa_s, cm)))
    print('%s z    AUROC %.3f F1 %.3f@%.3f' % (split, auroc(z, cm), *best_f1(z, cm)))
    print('%s rat  AUROC %.3f F1 %.3f@%.3f' % (split, auroc(ratio, cm), *best_f1(ratio, cm)))
    print('%s qrk  AUROC %.3f F1 %.3f@%.3f' % (split, auroc(qrank, cm), *best_f1(qrank, cm)))
