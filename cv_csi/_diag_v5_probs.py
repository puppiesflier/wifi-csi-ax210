"""对比 v4/v5 概率原始质量: 活跃 AUROC/最优F1、动作核心帧准确率、文件共识准确率."""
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
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(len(score)) + 1
    return float((ranks[label].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report(D, split, tag):
    n_tot = 0; n_fa = 0; n_core = 0; n_core_ok = 0
    pa_all, y_all = [], []
    file_ok_mean = 0; file_ok_paw = 0; nw = 0
    per_act = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(D['s'] == sj)
        if len(mk) == 0:
            continue
        f = D['f'][mk]; e = D['e'][mk]; y = D['y'][mk]
        pa = D['pa_%d' % sj].astype(float); p11 = D['p11_%d' % sj].astype(float)
        acts11 = [str(a) for a in D['acts11_%d' % sj]]
        cm = np.zeros(len(mk), bool)
        for i in range(len(mk)):
            r = rmap[str(f[i])]
            cm[i] = V4.core_mask(r['kps'], REF[sj], r['action'])[int(e[i])]
        pa_all.append(pa); y_all.append(cm)
        pa_s = V3.smooth_all(pa, f, e, 9)
        p11_s = V3.smooth_all(p11, f, e, 9)
        # per core frame accuracy of p11 (frame-level)
        sel = cm & (y != 'stand')
        if sel.any():
            pred = np.array(acts11)[p11_s[sel].argmax(1)]
            n_core_ok += int((pred == y[sel]).sum())
            n_core += int(sel.sum())
            for a in sorted(set(y[sel].tolist())):
                ma = (y[sel] == a)
                per_act.setdefault(a, [0, 0])
                per_act[a][0] += int((pred[ma] == a).sum()); per_act[a][1] += int(ma.sum())
        # file consensus
        for fh in np.unique(f):
            ii = np.flatnonzero(f == fh)
            a_true = rmap[str(fh)]['action']
            score = p11_s[ii].mean(0)
            p_mean = acts11[int(score.argmax())]
            score2 = (p11_s[ii] * pa_s[ii, None]).sum(0)
            p_paw = acts11[int(score2.argmax())]
            file_ok_mean += (p_mean == a_true) * len(ii)
            file_ok_paw += (p_paw == a_true) * len(ii)
            nw += len(ii)
    pa_all = np.concatenate(pa_all); y_all = np.concatenate(y_all)
    # best threshold F1
    bestf1 = (0, 0)
    for thr in np.linspace(0.05, 0.95, 19):
        pr = pa_all > thr
        tp = (pr & y_all).sum(); fp = (pr & ~y_all).sum(); fn = (~pr & y_all).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > bestf1[0]:
            bestf1 = (f1, thr)
    print('%-6s %-5s AUROC %.3f bestF1 %.3f@thr%.2f posRate %.2f | coreAcc(frame) %.3f | fileAcc mean %.3f pa_w %.3f' % (
        tag, 'val' if len(set(D['f'])) == 16 else 'test', auroc(pa_all, y_all),
        bestf1[0], bestf1[1], y_all.mean(), n_core_ok / max(n_core, 1),
        file_ok_mean / nw, file_ok_paw / nw))
    print('   per-action core acc: ' + ' '.join('%s %.2f(%d)' % (a[:5], s_ / max(c, 1), c)
                                               for a, (s_, c) in sorted(per_act.items())))


for tag, pv, pt in (
        ('v4', 'setting1_v4_val_probs.npz', 'setting1_v4_test_probs.npz'),
        ('v5', 'setting1_v5_val_probs.npz', 'setting1_v5_test_probs.npz'),
        ('v6', 'setting1_v6_val_probs.npz', 'setting1_v6_test_probs.npz')):
    report(V3.load_probs(RES + '\\' + pv), val, tag)
    report(V3.load_probs(RES + '\\' + pt), test, tag)
