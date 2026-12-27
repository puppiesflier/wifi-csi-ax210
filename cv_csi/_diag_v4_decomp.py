"""v4 test/val 误差分解: 活跃门控 vs 文件级动作共识 各自贡献."""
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

cfg = dict(k=9, thr=0.7, mode='file_pa_weight', rest='action')


def run(split_name, split, D, tpl, rest):
    (r, P, names, active, sel5, Ys, Ms, f, e, s, y, fn) = V4.decode_split_v4(
        D, tpl, rest, rmap, REF, cfg)
    # 真值 core 标签
    truth_core = np.zeros(len(f), bool)
    for i in range(len(f)):
        rr = rmap[str(f[i])]
        cm = V4.core_mask(rr['kps'], REF[rr['subject']], rr['action'])
        truth_core[i] = cm[int(e[i])]
    wt = truth_core[sel5]; act = active[sel5]; predf = fn[sel5]; yt = y[sel5]
    S = s[sel5]
    ytayt = []
    for i in range(len(f)):
        rr = rmap[str(f[i])]
        ytayt.append(rr['action'])
    ytayt = np.array(ytayt)[sel5]

    def build(act_mask, act_src):
        out = np.zeros((len(f), 15, 2), 'float32')
        for i in range(len(f)):
            sj = int(s[i]); rr = rmap[str(f[i])]
            if act_mask[i]:
                a = rr['action'] if act_src == 'truth' else str(fn[i])
                out[i] = tpl.get((sj, a), REF[sj])
            else:
                a = rr['action'] if act_src == 'truth' else str(fn[i])
                if a == 'stand':
                    out[i] = rest[(sj, 'stand')]
                else:
                    out[i] = rest.get((sj, a), rest[(sj, 'stand')])
        return out
    res = {}
    for nm, am, asrc in (('predA+predAct', active, 'pred'),
                         ('truthA+predAct', truth_core, 'pred'),
                         ('predA+truthAct', active, 'truth'),
                         ('truthA+truthAct', truth_core, 'truth')):
        Pp = build(am, asrc)
        rr = M.eval_combined(Pp[sel5], Ys[sel5].astype('float32'), Ms[sel5], S, REF)
        res[nm] = rr
        print('  %-16s PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
            nm, rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3']))
    # 逐动作: 实际预测 vs oracle
    print('  逐动作 (pred / truthA+truthAct):')
    for a in sorted(set(ytayt.tolist())):
        m = ytayt == a
        r1 = M.eval_combined(P[sel5][m], Ys[sel5][m], Ms[sel5][m], S[m], REF)
        r2 = M.eval_combined(build(truth_core, 'truth')[sel5][m], Ys[sel5][m], Ms[sel5][m], S[m], REF)
        print('    %-22s n=%3d pred %.3f (gate %.2f/%.2f) oracle %.3f  dfacc %.2f' % (
            a, r1['n'], r1['pck'], act[m].mean(), wt[m].mean(), r2['pck'], (predf[m] == a).mean()))


tpl_te = V3.load_npz_dict(RES + r'\setting1_v4_tpl_trva.npz')
rest_te = V3.load_npz_dict(RES + r'\setting1_v4_rest_trva.npz')
D_te = V3.load_probs(RES + r'\setting1_v4_test_probs.npz')
print('=== test v4 误差分解 ===')
run('test', test, D_te, tpl_te, rest_te)
tpl_val = V3.load_npz_dict(RES + r'\setting1_v4_tpl_tr.npz')
rest_val = V3.load_npz_dict(RES + r'\setting1_v4_rest_tr.npz')
D_val = V3.load_probs(RES + r'\setting1_v4_val_probs.npz')
print('=== val v4 误差分解 ===')
run('val', val, D_val, tpl_val, rest_val)
