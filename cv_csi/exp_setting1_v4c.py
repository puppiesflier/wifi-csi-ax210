"""Setting 1 优化 v4c (方案第2步修正): 低阈值活跃门控 + 低置信度回退 扫描.

发现: v4 的活跃标签是稀疏核心帧, 训练后 pa 概率整体偏小 (val AUROC 0.67),
最优 F1 阈值仅 0.05~0.1, 而此前只扫了 0.3~0.7 -> 活跃门控几乎从不触发.
本脚本对 v4 (MLP) 与 v5 (时序混合) 两套概率, 在更低的阈值网格上重新扫活跃门控/回退配置,
val 选配置, test 报告.

用法: python exp_setting1_v4c.py --probs v4,v5
"""
import argparse
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4b as V4B           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
THRS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 0.7)
TAUS = (0.0, 0.1, 0.2, 0.3)
KS = (1, 5, 9, 21)


def run_probs(tag, D_val, D_te, tpl_val, rest_val, tpl_te, rest_te, rmap, REF, log):
    PC_val = {k: V4B.precompute(D_val, tpl_val, rest_val, k) for k in KS}
    PC_te = {k: V4B.precompute(D_te, tpl_te, rest_te, k) for k in KS}
    configs = []
    for agg in ('prob_mean', 'pa_weight'):
        for k in KS:
            for thr in THRS:
                for tau in TAUS:
                    for rest_m in ('lie_only', 'action'):
                        configs.append(('hard_%s_k%d_t%.2f_tau%.1f_%s' % (
                            agg, k, thr, tau, rest_m),
                            dict(agg=agg, k=k, thr=thr, tau=tau, rest=rest_m, soft=False)))
    log('=== %s val 扫描 (%d 配置) ===' % (tag, len(configs)))
    val_res = {}
    for nm, cfg in configs:
        r, *_ = V4B.decode_b(D_val, PC_val[cfg['k']], tpl_val, rest_val, rmap, REF, cfg)
        val_res[nm] = (r, cfg)
    order = sorted(val_res, key=lambda x: -val_res[x][0]['pck'])
    for nm in order[:15]:
        r = val_res[nm][0]
        log('  %-42s PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f facc %.3f' % (
            nm, r['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3'], r['facc']))
    best_nm = order[0]
    br, bcfg = val_res[best_nm]
    log('%s val 最优: %s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
        tag, best_nm, br['pck'], br['mpjpe'], br['ang'], br['ang_all'], br['e1'], br['e3'],
        br['facc'], br['aacc']))
    # val + test 解码
    (r_tv, P_val, s5v, Yv, Mv, fv, ev, sv, yv, fnv, actv_) = V4B.decode_b(
        D_val, PC_val[bcfg['k']], tpl_val, rest_val, rmap, REF, bcfg)
    (r_te, P_te, s5t, Yt, Mt, ft, et, st, yt, fnt, actt) = V4B.decode_b(
        D_te, PC_te[bcfg['k']], tpl_te, rest_te, rmap, REF, bcfg)
    log('%s test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
        tag, r_te['pck'], r_te['mpjpe'], r_te['ang'], r_te['ang_all'], r_te['e1'], r_te['e3'],
        r_te['facc'], r_te['aacc']))
    for subj in (1, 2, 3):
        m = st[s5t] == subj
        rr = M.eval_combined(P_te[s5t][m], Yt[s5t][m], Mt[s5t][m], st[s5t][m], REF)
        log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
            subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
    for a in sorted(set(yt[s5t].tolist())):
        m = yt[s5t] == a
        rr = M.eval_combined(P_te[s5t][m], Yt[s5t][m], Mt[s5t][m], st[s5t][m], REF)
        log('    %-22s n=%3d PCK %.3f angA %.1f facc %.2f aacc %.2f' % (
            a, rr['n'], rr['pck'], rr['ang'],
            float((fnt[s5t][m] == yt[s5t][m]).mean()),
            float((actt[s5t][m] == D_te['actv'].astype(int)[s5t][m]).mean())))
    np.savez_compressed(osp.join(RES, 'setting1_%sc_preds.npz' % tag),
                        P_val=P_val[s5v], Y_val=Yv[s5v], M_val=Mv[s5v], S_val=sv[s5v],
                        f_val=fv[s5v], e_val=ev[s5v],
                        P=P_te[s5t], Y=Yt[s5t], M=Mt[s5t], S=st[s5t],
                        f=ft[s5t], e=et[s5t], y=yt[s5t], file_pred=fnt[s5t],
                        active=actt[s5t].astype(int), cfg=best_nm)
    return best_nm, br, r_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probs', default='v4,v5')
    args = ap.parse_args()
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    for tag in args.probs.split(','):
        D_val = V3.load_probs(osp.join(RES, 'setting1_%s_val_probs.npz' % tag))
        D_te = V3.load_probs(osp.join(RES, 'setting1_%s_test_probs.npz' % tag))
        run_probs(tag, D_val, D_te, tpl_val, rest_val, tpl_te, rest_te, rmap, REF, log)
        log('')
    with open(osp.join(RES, 'setting1_v4c_scan_%s.log' % args.probs.replace(',', '_')),
              'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
