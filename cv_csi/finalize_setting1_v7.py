"""Setting 1 v7 最终整合: v4/v7 两条模板解码路径按 val 融合 + A 组回归 λ 融合.

产物: setting1_v7_final_preds.npz, setting1_v7_final.log
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
A_VAL = osp.join(RES, 'preds_val_A_group.npz')
A_TE = osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz')


def align_preds(a_np, f, e):
    idx = {(str(s), int(fr)): i for i, (s, fr) in enumerate(zip(a_np['src'], a_np['frame']))}
    ii = np.array([idx[(str(fi), int(ei))] for fi, ei in zip(f, e)])
    assert len(ii) == len(f)
    Y_a = a_np['Y'][ii] if 'Y' in a_np.files else None
    return a_np['pred'][ii], Y_a


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    z4 = np.load(osp.join(RES, 'setting1_v4_p12dec_preds.npz'), allow_pickle=True)
    z7 = np.load(osp.join(RES, 'setting1_v7_p12dec_preds.npz'), allow_pickle=True)
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    # 校验对齐
    for k in ('Y', 'f', 'e', 'S', 'M'):
        assert np.allclose(z4[k], z7[k]) if k in ('Y', 'M') else (z4[k] == z7[k]).all(), k
    Pv4, Pv7 = z4['P'].astype('float32'), z7['P'].astype('float32')
    Pv4v, Pv7v = z4['P_val'].astype('float32'), z7['P_val'].astype('float32')
    Y, M_, S, f, e, y = z4['Y'], z4['M'], z4['S'], z4['f'], z4['e'], z4['y']
    Yv, Mv, Sv, fv, ev, yv = z4['Y_val'], z4['M_val'], z4['S_val'], z4['f_val'], z4['e_val'], z4['y_val']

    av = np.load(A_VAL, allow_pickle=True); at = np.load(A_TE, allow_pickle=True)
    P_av, Y_av = align_preds(av, fv, ev)
    P_at, Y_at = align_preds(at, f, e)
    if Y_av is not None:
        assert np.allclose(Y_av, Yv, atol=1e-4)
    if Y_at is not None:
        assert np.allclose(Y_at, Y, atol=1e-4)

    def ev_(P, y_true=None, out=None):
        r = M.eval_combined(P, Y, M_, S, REF)
        return r

    log('=== 组件 (val / test) ===')
    for nm, pv, pt in (('v4-p12dec', Pv4v, Pv4), ('v7-p12dec', Pv7v, Pv7),
                       ('A-only', P_av, P_at)):
        rv = M.eval_combined(pv, Yv, Mv, Sv, REF)
        rt = ev_(pt)
        log('  %-10s val PCK %.4f angA %.2f | test PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            nm, rv['pck'], rv['ang'], rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3']))

    # 1) val 上选 w (v4/v7 路径融合权重)
    best_w = 0.0; best_val = -1
    for w in np.linspace(0, 1, 21):
        P = (1 - w) * Pv4v + w * Pv7v
        r = M.eval_combined(P, Yv, Mv, Sv, REF)
        if r['pck'] > best_val:
            best_val = r['pck']; best_w = float(w)
    log('val 选 w(v7)=%.2f -> val PCK %.4f' % (best_w, best_val))
    Pv_w = (1 - best_w) * Pv4v + best_w * Pv7v
    Pt_w = (1 - best_w) * Pv4 + best_w * Pv7

    # 2) val 上选 λ (与 A 组回归融合)
    best_lam = 0.0; best_val2 = -1
    for lam in (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3):
        P = (1 - lam) * Pv_w + lam * P_av
        r = M.eval_combined(P, Yv, Mv, Sv, REF)
        log('  lam=%.2f val PCK %.4f angA %.2f E1 %.3f E3 %.3f' % (
            lam, r['pck'], r['ang'], r['e1'], r['e3']))
        if r['pck'] > best_val2:
            best_val2 = r['pck']; best_lam = float(lam)
    log('val 选 lam=%.2f -> val PCK %.4f' % (best_lam, best_val2))
    Pv_f = (1 - best_lam) * Pv_w + best_lam * P_av
    Pt_f = (1 - best_lam) * Pt_w + best_lam * P_at

    log('')
    log('=== 最终 (val 选 w=%.2f, lam=%.2f) ===' % (best_w, best_lam))
    rv = M.eval_combined(Pv_f, Yv, Mv, Sv, REF)
    rt = ev_(Pt_f)
    log('val : PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rv['pck'], rv['mpjpe'], rv['ang'], rv['ang_all'], rv['e1'], rv['e3']))
    log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'], rt['e1'], rt['e3']))
    for subj in (1, 2, 3):
        m = S == subj
        rr = M.eval_combined(Pt_f[m], Y[m], M_[m], S[m], REF)
        log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
            subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3']))
    for a in sorted(set(y.tolist())):
        m = y == a
        rr = M.eval_combined(Pt_f[m], Y[m], M_[m], S[m], REF)
        log('    %-22s n=%3d PCK %.3f MPE %.4f angA %.1f E1 %.3f E3 %.3f' % (
            a, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3']))

    # 3) 与 v4 final 对比
    zf = np.load(osp.join(RES, 'setting1_v4_final_preds.npz'), allow_pickle=True)
    rf = M.eval_combined(zf['P'], zf['Y'], zf['M'], zf['S'], REF)
    log('对比 v4 final: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        rf['pck'], rf['mpjpe'], rf['ang'], rf['ang_all'], rf['e1'], rf['e3']))

    np.savez_compressed(osp.join(RES, 'setting1_v7_final_preds.npz'),
                        P=Pt_f, Y=Y, M=M_, S=S, f=f, e=e, y=y,
                        P_val=Pv_f, Y_val=Yv, M_val=Mv, S_val=Sv,
                        f_val=fv, e_val=ev, y_val=yv,
                        w=best_w, lam=best_lam,
                        P_w=Pt_w, P_val_w=Pv_w)
    np.savez_compressed(osp.join(RES, 'setting1_v7_final_tpl.npz'),
                        P=Pt_w, Y=Y, M=M_, S=S, f=f, e=e, y=y)
    with open(osp.join(RES, 'setting1_v7_final.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
