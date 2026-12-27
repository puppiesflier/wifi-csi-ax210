"""Setting 1 继续优化的受控模拟: 拆开"动作判定"与"模板本身"各贡献多少.

val 上三个对照 (都不碰 test):
    A 当前 v9         : p12 预测动作 + pa 预测活跃     (val PCK 0.8959 / E1 0.323 / E3 0.330)
    B oracle 动作     : 真值动作 + pa 预测活跃         (分类器误判的代价)
    C oracle 动作+活跃 : 真值动作 + 真值 core_mask     (模板路线的上界)

判读:
    若 C 的 E1/E3 仍低  -> 单模板=平均姿态, 没带动作过程信息, 模板路线到顶, 应转回归/子模板;
    若 C 高而 B 低       -> 瓶颈在动作判定 (分类器/门控), 值得做窗口级判定/特征;
    若 B≈C 且都高于 A   -> 主要瓶颈就是分类器, 门控影响小.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}

    tpl = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
    rest = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))

    D = np.load(osp.join(RES, 'setting1_v9_val_probs.npz'), allow_pickle=True)
    f, e, s, y, core = D['f'], D['e'], D['s'], D['y'], D['core']
    sel5 = (e % 5 == 4)
    Yv = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])]).astype('float32')
    Mv = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
    Sv, yv = s[sel5], y[sel5]

    z9 = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)

    # 全窗口 (含非 sel5) 的索引: 用来算 pa 平滑
    pa_s = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        pa_s[sj] = (mk, V3.smooth_all(D['pa_%d' % sj].astype('float64'),
                                      f[mk], e[mk], 21))

    def build(mode, thr=0.7):
        """mode='cur'|'oracle_act'|'full'."""
        P = np.zeros((len(Yv), 15, 2), dtype='float32')
        for j, ii in enumerate(np.flatnonzero(sel5)):
            sj = int(s[ii]); ff, ee = f[ii], e[ii]
            act_true = str(y[ii])
            if mode == 'cur':
                act = str(z9['file_pred_val'][j]); act_ok = bool(z9['active_val'][j])
            else:
                act = act_true
                if mode == 'full':
                    act_ok = bool(core[ii]) if act_true != 'stand' else False
                else:
                    mk, ps = pa_s[sj]
                    act_ok = bool(ps[np.flatnonzero((f[mk] == ff) & (e[mk] == ee))[0]] > thr)
            if act_ok:
                P[j] = tpl.get((sj, act), REF[sj])
            else:
                P[j] = rest.get((sj, act), rest.get((sj, 'stand'), REF[sj]))
        return P

    names = {'cur': 'A 当前 v9 (p12预测动作+pa预测活跃)',
             'oracle_act': 'B oracle动作 (真值动作+pa预测活跃)',
             'full': 'C oracle动作+oracle活跃 (模板路线全上界)'}
    res = {}
    for mode in ('cur', 'oracle_act', 'full'):
        P = build(mode)
        r = M.eval_combined(P, Yv, Mv, Sv, REF)
        res[mode] = (P, r)
        print('%-40s PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
            names[mode], r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))

    print('\n逐动作 (E1 只报有活跃帧的类):')
    for a in sorted(set(yv.tolist())):
        if a == 'stand':
            continue
        m = yv == a
        row = ['%-20s n=%3d' % (a, int(m.sum()))]
        for mode in ('cur', 'oracle_act', 'full'):
            rr = M.eval_combined(res[mode][0][m], Yv[m], Mv[m], Sv[m], REF)
            row.append('%s: PCK %.3f E1 %.3f E3 %.3f' % (mode, rr['pck'], rr['e1'], rr['e3']))
        print('  ' + ' | '.join(row))


if __name__ == '__main__':
    main()
