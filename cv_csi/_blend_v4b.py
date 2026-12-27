"""将指定预测 npz (含 P_val/P/Y_val/... f_val/e_val/S_val) 与 A 组回归在 val 选 λ 融合, test 报告."""
import argparse
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

RES = r'D:\WiFi-CSI\results'
A_VAL = osp.join(RES, 'preds_val_A_group.npz')
A_TE = osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--save', default='')
    args = ap.parse_args()
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(r'D:\WiFi-CSI\cv_csi\new_tata')
    REF = T.standing_ref_poses(recs); M.REF = REF
    d = np.load(args.preds, allow_pickle=True)
    av = np.load(A_VAL, allow_pickle=True)
    at = np.load(A_TE, allow_pickle=True)
    amap = {(str(av['src'][i]), int(av['frame'][i])): i for i in range(len(av['src']))}
    idxv = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f_val'], d['e_val'])])
    assert (idxv >= 0).all(), (idxv < 0).sum()
    PA_v = av['pred'][idxv].astype('float32')
    Pv, Yv, Mv, Sv = d['P_val'], d['Y_val'], d['M_val'], d['S_val']
    r0 = M.eval_combined(Pv, Yv, Mv, Sv, REF)
    print('val template: PCK %.4f MPE %.4f angA %.2f' % (r0['pck'], r0['mpjpe'], r0['ang']))
    best = (-1, 0.0)
    for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
        r = M.eval_combined((1 - lam) * Pv + lam * PA_v, Yv, Mv, Sv, REF)
        print('  val λ=%.2f PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
            lam, r['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3']))
        if r['pck'] > best[0]:
            best = (r['pck'], lam)
    lam = best[1]
    print('val 选中 λ=%.2f (PCK %.4f)' % (lam, best[0]))
    lam_sub = {}
    for subj in (1, 2, 3):
        m = Sv == subj
        bb = (-1, lam)
        for l2 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]:
            r = M.eval_combined((1 - l2) * Pv[m] + l2 * PA_v[m], Yv[m], Mv[m], Sv[m], REF)
            if r['pck'] > bb[0]:
                bb = (r['pck'], l2)
        lam_sub[subj] = bb[1]
        print('  val subj%d best λ=%.2f PCK %.4f (global λ %.2f: %.4f)' % (
            subj, bb[1], bb[0], lam,
            M.eval_combined((1 - lam) * Pv[m] + lam * PA_v[m], Yv[m], Mv[m], Sv[m], REF)['pck']))
    amap = {(str(at['src'][i]), int(at['frame'][i])): i for i in range(len(at['src']))}
    idxt = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f'], d['e'])])
    assert (idxt >= 0).all(), (idxt < 0).sum()
    PA_t = at['pred'][idxt].astype('float32')
    Pt, Yt, Mt, St = d['P'], d['Y'], d['M'], d['S']
    print('test template: ', {k: round(v, 4) for k, v in M.eval_combined(Pt, Yt, Mt, St, REF).items()})
    Pb = (1 - lam) * Pt + lam * PA_t
    r = M.eval_combined(Pb, Yt, Mt, St, REF)
    print('test blend λ=%.2f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        lam, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
    Pbs = np.zeros_like(Pt)
    for subj in (1, 2, 3):
        m = St == subj
        Pbs[m] = (1 - lam_sub[subj]) * Pt[m] + lam_sub[subj] * PA_t[m]
        rr = M.eval_combined(Pbs[m], Yt[m], Mt[m], St[m], REF)
        print('  subj%d λ=%.2f: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
            subj, lam_sub[subj], rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
    rs = M.eval_combined(Pbs, Yt, Mt, St, REF)
    print('test blend per-subj λ: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rs['pck'], rs['mpjpe'], rs['ang'], rs['ang_all'], rs['e1'], rs['e3']))
    if args.save:
        np.savez_compressed(args.save, P=Pb.astype('float32'), P_sub=Pbs.astype('float32'),
                            P_tpl=Pt.astype('float32'), Y=Yt, M=Mt, S=St, f=d['f'], e=d['e'],
                            lam=lam, lam_sub=np.array([lam_sub[1], lam_sub[2], lam_sub[3]]))


if __name__ == '__main__':
    main()
