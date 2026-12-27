"""v4 动作混淆矩阵 + A组回归偏离量作为活跃分数的 AUROC."""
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
    pos = score[label]; neg = score[~label]
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(len(score)) + 1
    return float((ranks[label].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


for tag, pv, pt, avp, atp in (
        ('v4', 'setting1_v4_val_probs.npz', 'setting1_v4_test_probs.npz',
         'preds_val_A_group.npz', r'wiflow_ax210_new_file_boneonly\preds_test.npz'),):
    for split, pp, ap in (('val', pv, avp), ('test', pt, atp)):
        D = V3.load_probs(RES + '\\' + pp)
        A = np.load(RES + '\\' + ap, allow_pickle=True)
        amap = {(str(A['src'][i]), int(A['frame'][i])): A['pred'][i].astype('float32')
                for i in range(len(A['src']))}
        n = len(D['f'])
        cm = np.zeros(n, bool)
        pa_conf = np.zeros(n); dev = np.full(n, np.nan)
        for i in range(n):
            r = rmap[str(D['f'][i])]
            cm[i] = V4.core_mask(r['kps'], REF[r['subject']], r['action'])[int(D['e'][i])]
            key = (str(D['f'][i]), int(D['e'][i]))
            if key in amap:
                dev[i] = np.linalg.norm(amap[key] - REF[r['subject']], axis=-1).max()
        for sj in (1, 2, 3):
            mk = np.flatnonzero(D['s'] == sj)
            if len(mk):
                pa_conf[mk] = D['pa_%d' % sj]
        sel = ~np.isnan(dev)
        print('%s %s: AUROC pa %.3f | A-dev %.3f | n=%d/%d matched' % (
            tag, split, auroc(pa_conf, cm), auroc(dev[sel], cm[sel]), sel.sum(), n))
        # 混淆 (core 帧, p11 smoothed k9)
        if split == 'test':
            for sj in (1, 2, 3):
                mk = np.flatnonzero(D['s'] == sj)
                if not len(mk):
                    continue
                f = D['f'][mk]; e = D['e'][mk]; y = D['y'][mk]
                p11 = D['p11_%d' % sj].astype(float)
                acts11 = [str(a) for a in D['acts11_%d' % sj]]
                p11s = V3.smooth_all(p11, f, e, 9)
                selc = cm[mk] & (y != 'stand')
                pred = np.array(acts11)[p11s[selc].argmax(1)]
                for a in sorted(set(y[selc].tolist())):
                    ma = (y[selc] == a)
                    vals, cnts = np.unique(pred[ma], return_counts=True)
                    order = np.argsort(-cnts)
                    print('  s%d %-22s pred: %s' % (
                        sj, a, ', '.join('%s×%d' % (vals[j], cnts[j]) for j in order[:4])))
