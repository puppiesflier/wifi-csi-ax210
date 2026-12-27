"""v10 诊断: v9 final 的逐动作 / 逐文件表现 + A 组回归逐动作对照 + oracle 上界."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def per_action(P, Y, M_, S, y, REF, tag, out):
    out.append('--- %s ---' % tag)
    for a in sorted(set(y.tolist())):
        m = y == a
        r = M.eval_combined(P[m], Y[m], M_[m], S[m], REF)
        out.append('  %-22s n=%3d PCK %.3f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
            a, r['n'], r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))


def align(a_np, f, e):
    idx = {(str(s), int(fr)): i for i, (s, fr) in enumerate(zip(a_np['src'], a_np['frame']))}
    ii = np.array([idx[(str(fi), int(ei))] for fi, ei in zip(f, e)])
    return a_np['pred'][ii]


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    z = np.load(osp.join(RES, 'setting1_v9_final_preds.npz'), allow_pickle=True)
    out = []
    P, Y, M_, S, f, e, y = z['P'], z['Y'], z['M'], z['S'], z['f'], z['e'], z['y']
    Pv, Yv, Mv, Sv, fv, ev, yv = (z['P_val'], z['Y_val'], z['M_val'], z['S_val'],
                                  z['f_val'], z['e_val'], z['y_val'])
    r = M.eval_combined(P, Y, M_, S, REF)
    rv = M.eval_combined(Pv, Yv, Mv, Sv, REF)
    out.append('v9 final test: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
    out.append('v9 final val : PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rv['pck'], rv['mpjpe'], rv['ang'], rv['ang_all'], rv['e1'], rv['e3']))
    per_action(P, Y, M_, S, y, REF, 'v9 test', out)
    per_action(Pv, Yv, Mv, Sv, yv, REF, 'v9 val', out)

    # A 组回归逐动作
    Av = align(np.load(osp.join(RES, 'preds_val_A_group.npz'), allow_pickle=True), fv, ev)
    At = align(np.load(osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'),
                       allow_pickle=True), f, e)
    per_action(At, Y, M_, S, y, REF, 'A-group test', out)
    per_action(Av, Yv, Mv, Sv, yv, REF, 'A-group val', out)

    # 文件级: v9 的 file_pred 从 p12dec 里取
    z9 = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)
    for tag, fp, yy, ff, ss, ee in (('test', z9['file_pred'], z9['y'], z9['f'], z9['S'], z9['e']),
                                     ('val', z9['file_pred_val'], z9['y_val'], z9['f_val'],
                                      z9['S_val'], z9['e_val'])):
        out.append('--- file preds (%s) ---' % tag)
        for fh in np.unique(ff):
            m = ff == fh
            gt = yy[m][0]
            preds = sorted(set(fp[m].tolist()))
            acc = float((fp[m] == yy[m]).mean())
            out.append('  %-26s subj%d gt=%-20s pred=%-28s acc %.2f n=%d' % (
                fh, int(ss[m][0]), gt, ','.join(preds), acc, int(m.sum())))
    with open(osp.join(RES, 'diag_setting1_v10.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
