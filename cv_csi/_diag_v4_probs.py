"""诊断 v4 与 v3 概率: 文件级动作共识/活跃门控/逐类准确率."""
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


def file_summary(D, split, tag, labels_from_core=True):
    files = sorted(set(r['file'] for r in split))
    print('\n=== %s (%s) ===' % (tag, 'val' if len(files) == 16 else 'test'))
    n_ok_all = 0; n_ok_act = 0; n_tot = 0
    for fh in files:
        r = rmap[fh]; sj = r['subject']; a = r['action']
        idx = np.flatnonzero((D['f'] == fh))
        if len(idx) == 0:
            continue
        # per-subject arrays (idx within subject subset)
        sidx = np.flatnonzero(D['s'] == sj)
        pos = np.searchsorted(sidx, idx)  # idx sorted? D order is rec order, so yes
        pa = D['pa_%d' % sj][pos]; p11 = D['p11_%d' % sj][pos]
        acts11 = [str(x) for x in D['acts11_%d' % sj]]
        y = D['y'][idx]; e = D['e'][idx]
        pa_s = V3.smooth_all(pa, D['f'][idx], e, 9)
        p11_s = V3.smooth_all(p11, D['f'][idx], e, 9)
        # file consensus: log mean over all windows
        score_all = np.log(np.clip(p11_s, 1e-9, 1)).mean(0)
        pred_all = acts11[int(score_all.argmax())]
        score_act = (p11_s * pa_s[:, None]).sum(0)
        pred_paw = acts11[int(score_act.argmax())]
        # frame-level acc on true core frames
        cm = V4.core_mask(r['kps'], REF[sj], a)
        core_e = cm[e]
        if core_e.sum() > 0:
            p11_ev = p11_s[core_e]
            ok = (np.array(acts11)[p11_ev.argmax(1)] == a).mean() if a != 'stand' else float('nan')
        else:
            ok = float('nan')
        act_pred = (pa_s > 0.7)
        print('%-8s s%d %-22s n=%3d core=%.2f true=%s | file_all=%-16s pa_w=%-16s frameCoreAcc=%.2f actPred=%.2f (coreT=%.2f) pa[core,non]=%.2f,%.2f' % (
            fh, sj, a, len(idx), core_e.mean(), a, pred_all, pred_paw, ok,
            act_pred.mean(), core_e.mean(),
            pa[core_e].mean() if core_e.any() else -1, pa[~core_e].mean() if (~core_e).any() else -1))
        n_tot += len(idx)
        n_ok_all += (pred_all == a) * len(idx)
        n_ok_act += (pred_paw == a) * len(idx)
    print('weighted file acc: file_all=%.3f pa_w=%.3f' % (n_ok_all / n_tot, n_ok_act / n_tot))


Dv3 = V3.load_probs(RES + r'\setting1_v3_val_probs.npz')
Dv4 = V3.load_probs(RES + r'\setting1_v4_val_probs.npz')
Dv3t = V3.load_probs(RES + r'\setting1_v3_test_probs.npz')
Dv4t = V3.load_probs(RES + r'\setting1_v4_test_probs.npz')
file_summary(Dv3, val, 'v3')
file_summary(Dv4, val, 'v4')
file_summary(Dv3t, test, 'v3')
file_summary(Dv4t, test, 'v4')
