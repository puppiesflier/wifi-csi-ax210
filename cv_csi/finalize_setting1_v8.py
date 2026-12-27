"""Setting 1 v8 最终整合: v4/v7/v8 p12 模板解码路径 val 融合 + A 组回归 λ 融合.

v8 改动: 活跃头特征加入文件内逐维秩特征 (df_z_rank 2304 维);
train+val 91 文件 3 折实例 CV (含 left_lift/walk 等全部 12 类) 上活跃 AUROC:
df_z .7733 -> df_z_rank .7903, left_lift .456 -> .571。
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
    z8 = np.load(osp.join(RES, 'setting1_v8_p12dec_box_preds.npz'), allow_pickle=True)
    z8g = np.load(osp.join(RES, 'setting1_v8_p12dec_gauss_preds.npz'), allow_pickle=True)
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    for k in ('Y', 'f', 'e', 'S', 'M'):
        for z in (z7, z8, z8g):
            assert np.allclose(z4[k], z[k]) if k in ('Y', 'M') else (z4[k] == z[k]).all(), k
    Y, M_, S, f, e, y = z4['Y'], z4['M'], z4['S'], z4['f'], z4['e'], z4['y']
    Yv, Mv, Sv, fv, ev, yv = z4['Y_val'], z4['M_val'], z4['S_val'], z4['f_val'], z4['e_val'], z4['y_val']
    av = np.load(A_VAL, allow_pickle=True); at = np.load(A_TE, allow_pickle=True)
    P_av, _ = align_preds(av, fv, ev)
    P_at, _ = align_preds(at, f, e)
    P4, P4v = z4['P'].astype('float32'), z4['P_val'].astype('float32')
    P7, P7v = z7['P'].astype('float32'), z7['P_val'].astype('float32')
    P8, P8v = z8['P'].astype('float32'), z8['P_val'].astype('float32')
    P8g, P8gv = z8g['P'].astype('float32'), z8g['P_val'].astype('float32')

    log('=== 组件 (val / test) ===')
    for nm, pv, pt in (('v4-p12dec', P4v, P4), ('v7-p12dec', P7v, P7),
                       ('v8-p12dec', P8v, P8), ('v8-gauss', P8gv, P8g),
                       ('A-only', P_av, P_at)):
        rv = M.eval_combined(pv, Yv, Mv, Sv, REF)
        rt = M.eval_combined(pt, Y, M_, S, REF)
        log('  %-10s val PCK %.4f angA %.2f | test PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            nm, rv['pck'], rv['ang'], rt['pck'], rt['mpjpe'], rt['ang'], rt['ang_all'],
            rt['e1'], rt['e3']))

    # 1) val 上选 v4/v7/v8 三个路径的权重 (v4 权重 = 1-w7-w8)
    best = (-1, 0.0, 0.0)
    for w7 in np.linspace(0, 1, 21):
        for w8 in np.linspace(0, 1 - w7, int(round((1 - w7) * 20)) + 1):
            w4 = 1 - w7 - w8
            P = w4 * P4v + w7 * P7v + w8 * P8v
            r = M.eval_combined(P, Yv, Mv, Sv, REF)
            if r['pck'] > best[0]:
                best = (r['pck'], float(w7), float(w8))
    best_val, best_w7, best_w8 = best
    best_w4 = 1 - best_w7 - best_w8
    log('val 选权重: v4=%.2f v7=%.2f v8=%.2f -> val PCK %.4f' % (
        best_w4, best_w7, best_w8, best_val))
    Pv_w = best_w4 * P4v + best_w7 * P7v + best_w8 * P8v
    Pt_w = best_w4 * P4 + best_w7 * P7 + best_w8 * P8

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
    log('=== 最终 (val 选 v4=%.2f v7=%.2f v8=%.2f, lam=%.2f) ===' % (
        best_w4, best_w7, best_w8, best_lam))
    rv = M.eval_combined(Pv_f, Yv, Mv, Sv, REF)
    rt = M.eval_combined(Pt_f, Y, M_, S, REF)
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
    # 对比 v7 final
    z7f = np.load(osp.join(RES, 'setting1_v7_final_preds.npz'), allow_pickle=True)
    r7 = M.eval_combined(z7f['P'], z7f['Y'], z7f['M'], z7f['S'], REF)
    log('对比 v7 final: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        r7['pck'], r7['mpjpe'], r7['ang'], r7['ang_all'], r7['e1'], r7['e3']))

    np.savez_compressed(osp.join(RES, 'setting1_v8_final_preds.npz'),
                        P=Pt_f, Y=Y, M=M_, S=S, f=f, e=e, y=y,
                        P_val=Pv_f, Y_val=Yv, M_val=Mv, S_val=Sv,
                        f_val=fv, e_val=ev, y_val=yv,
                        w4=best_w4, w7=best_w7, w8=best_w8, lam=best_lam,
                        P_w=Pt_w, P_val_w=Pv_w)
    with open(osp.join(RES, 'setting1_v8_final.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
