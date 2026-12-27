"""Setting 1 v10 抬手类细粒度纠错: 专用 3 类分类器 (left/right/both_lift) 细化文件级动作.

CV (91 文件, exp_setting1_v10_lift_cv.py): 专用分类器 0.900 (18/20) vs pooled p12 0.750 (15/20).
本脚本:
    1) train75 训练 -> val 预测; train+val91 训练 -> test 预测 (3 seeds, 窗口级 CE, 类别均衡);
    2) 文件级动作修正: 若 p12 预测属于触发集合且抬手分类器置信度 > thr, 用抬手分类器替换动作;
    3) val 选触发集合/thr, test 报告 (v4 0.10 + v9 0.90 同 v9 final).
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v7_dec as DEC        # noqa: E402
import exp_setting1_v10_dec as D10       # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
LIFT = ['both_lift', 'left_lift', 'right_lift']
TURN = ['left_turn', 'right_turn']


def feats_all(recs):
    out = {}
    for r in recs:
        F, es = ACV.feats_file(r)
        out[r['file']] = F['base20'].astype('float32')
    return out


def train_lift(tr_recs, Ftr, seeds=(0, 1, 2)):
    """训练抬手 3 类分类器, 返回 (clfs, stats)."""
    stats = {}
    for sj in (1, 2, 3):
        ids = [r for r in tr_recs if r['subject'] == sj]
        Xsj = np.concatenate([Ftr[r['file']] for r in ids], 0)
        stats[sj] = (Xsj.mean(0), np.maximum(Xsj.std(0), 1e-6))
    lift = [r for r in tr_recs if r['action'] in LIFT]
    c2i = {a: i for i, a in enumerate(LIFT)}
    Xtr = np.concatenate([((Ftr[r['file']] - stats[r['subject']][0]) / stats[r['subject']][1]).astype('float32')
                          for r in lift], 0)
    ytr = np.concatenate([np.full(len(Ftr[r['file']]), c2i[r['action']]) for r in lift])
    ccnt = np.bincount(ytr, minlength=3).astype('float64')
    sw = (1.0 / np.maximum(ccnt[ytr], 1.0)).astype('float32'); sw /= sw.mean()
    clfs = [ACV.fit_ce(Xtr, ytr, 3, sw, seed=s, epochs=40) for s in seeds]
    return clfs, stats


def predict_lift(clfs, stats, recs, Fev):
    out = {}
    with torch.no_grad():
        for r in recs:
            mu, sd = stats[r['subject']]
            Xe = ((Fev[r['file']] - mu) / sd).astype('float32')
            p = np.mean([torch.softmax(clf(torch.from_numpy(Xe)), 1).numpy() for clf in clfs], 0)
            out[r['file']] = ACV.smooth_box(p, 21).mean(0)
    return out


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    print('computing features...', flush=True)
    Ftr = feats_all(train + val)
    Fte = feats_all(test)

    clfs_v, st_v = train_lift(train, Ftr)
    lift_v = predict_lift(clfs_v, st_v, val, Ftr)
    clfs_t, st_t = train_lift(train + val, Ftr)
    lift_t = predict_lift(clfs_t, st_t, test, Fte)
    print('lift classifiers trained', flush=True)

    ctx = {}
    for split, tpl, rest, liftp in (('val', tpl_val, rest_val, lift_v),
                                    ('test', tpl_te, rest_te, lift_t)):
        D4, ps4 = DEC.prep_split('v4', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        D9, ps9 = DEC.prep_split('v9', split, rmap, REF, tpl, rest, ['v6'], ks=(21,))
        c4 = D10.get_codes(ps4, 'v4', split); c9 = D10.get_codes(ps9, 'v9', split)
        sel5, Y, M_, S, y = D10.sel_arrays(D9, rmap)
        ctx[split] = dict(D9=D9, ps4=ps4, ps9=ps9, c4=c4, c9=c9, liftp=liftp,
                          sel5=sel5, Y=Y, M=M_, S=S, y=y)

    def refine_codes(ps, codes, liftp, trigger, thr):
        new = {}
        for sj, c in codes.items():
            c = c.copy()
            acts12 = ps[sj]['acts12']; fs = ps[sj]['fs']
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                pred = str(acts12[int(c[ii[0]])])
                if pred not in trigger:
                    continue
                p = liftp.get(str(fh))
                if p is None:
                    continue
                j = int(np.argmax(p))
                if float(p[j]) >= thr:
                    c[ii] = acts12.index(LIFT[j])
            new[sj] = c
        return new

    def eval_cfg(split, trigger, thr, w4=0.10):
        c = ctx[split]
        P_sj = {}
        for tag, ps, codes, tau in (('4', c['ps4'], c['c4'], 0.30),
                                    ('9', c['ps9'], c['c9'], 0.15)):
            codes2 = refine_codes(ps, codes, c['liftp'], trigger, thr) if trigger else codes
            P = {}
            for sj, p in ps.items():
                al = (p['sm'][('pa', 'v6', 21)] > 0.7).astype('float32')
                P[sj] = DEC.build_P(p, codes2[sj], al, 'action')
            P_sj[tag] = D10.assemble(ps, P, c['D9'], c['sel5'])
        P = w4 * P_sj['4'] + (1 - w4) * P_sj['9']
        return M.eval_combined(P, c['Y'], c['M'], c['S'], REF), P

    rv, _ = eval_cfg('val', None, 1.0)
    rt, _ = eval_cfg('test', None, 1.0)
    print('baseline (v9 final): val PCK %.4f E1 %.3f E3 %.3f | test PCK %.4f E1 %.3f E3 %.3f' % (
        rv['pck'], rv['e1'], rv['e3'], rt['pck'], rt['e1'], rt['e3']))
    # 打印 val/test 上被触发文件的抬手分类器输出
    for split in ('val', 'test'):
        c = ctx[split]
        for fh, p in c['liftp'].items():
            pred = None
            for sj, ps in c['ps9'].items():
                fs = ps['fs']
                if fh in set(fs.tolist()):
                    idx = int(c['c9'][sj][np.flatnonzero(fs == fh)[0]])
                    pred = str(ps['acts12'][idx])
            print('  %s %-26s gt=%-20s p12pred=%-20s lift=%s' % (
                split, fh, rmap[fh]['action'], pred,
                {LIFT[i]: round(float(p[i]), 2) for i in range(3)}))

    rows = []
    for trigger in ((LIFT,), (LIFT + TURN,)):
        for thr in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
            rv, _ = eval_cfg('val', trigger, thr)
            rows.append((rv['pck'], trigger, thr, rv))
    rows.sort(key=lambda x: -x[0])
    print('\nval 结果 (按 PCK):')
    for pck, trigger, thr, rv in rows:
        print('  trigger=%s thr=%.1f | val PCK %.4f E1 %.3f E3 %.3f' % (
            'lift+turn' if len(trigger) > 3 else 'lift', thr, rv['pck'], rv['e1'], rv['e3']))
    _, trigger, thr, rv = rows[0]
    rt, Pt = eval_cfg('test', trigger, thr)
    print('\nval 最优 -> trigger=%s thr=%.1f | test PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        'lift+turn' if len(trigger) > 3 else 'lift', thr,
        rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3']))


if __name__ == '__main__':
    main()
