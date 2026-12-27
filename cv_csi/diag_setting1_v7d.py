"""Setting 1 v7 诊断: A 组回归预测的姿态能否作为活跃门控/动作分类信号."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    tpl = {}
    for tag, tr in (('val', train), ('test', train + val)):
        pass
    tpl_v = V4.core_templates_from(train, REF)
    tpl_t = V4.core_templates_from(train + val, REF)
    rest_v = V4.rest_templates_from(train, REF)
    rest_t = V4.rest_templates_from(train + val, REF)

    for split_nm, rec_sp, apath, tpl_, rest_ in (
            ('val', val, 'preds_val_A_group.npz', tpl_v, rest_v),
            ('test', test, osp.join('wiflow_ax210_new_file_boneonly', 'preds_test.npz'),
             tpl_t, rest_t)):
        a = np.load(osp.join(RES, apath), allow_pickle=True)
        P = a['pred'].astype('float64'); src = a['src']; fr = a['frame']
        S = np.array([rmap[str(ff)]['subject'] for ff in src])
        Y = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(src, fr)])
        M_ = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(src, fr)])
        act = np.array([rmap[str(ff)]['action'] for ff in src])
        core = np.array([V4.core_mask(rmap[str(ff)]['kps'], REF[int(ss)], aa)[int(ee)]
                         for ff, ee, ss, aa in zip(src, fr, S, act)])
        ref_stack = np.stack([REF[int(ss)] for ss in S])
        dA = np.linalg.norm(P - ref_stack, axis=-1).max(1)
        dT = np.linalg.norm(Y - ref_stack, axis=-1).max(1)
        print('\n==== %s A-group n=%d ====' % (split_nm, len(P)))
        rA = M.eval_combined(P.astype('float32'), Y.astype('float32'), M_, S, REF)
        print('  A-only: PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
            rA['pck'], rA['mpjpe'], rA['ang'], rA['e1'], rA['e3']))
        print('  active AUROC: dA %.4f | dT(true skeleton) %.4f' % (
            auroc(dA, core), auroc(dT, core)))
        # 按动作
        for aa in sorted(set(act.tolist())):
            m = (act == aa)
            if core[m].sum() in (0, m.sum()):
                print('    %-22s core=%.2f dA mean %.3f' % (aa, core[m].mean(), dA[m].mean()))
            else:
                print('    %-22s core=%.2f dA(act) %.3f dA(rest) %.3f AUROC %.3f' % (
                    aa, core[m].mean(), dA[m & (core == 1)].mean(), dA[m & (core == 0)].mean(),
                    auroc(dA[m], core[m])))
        # 最近模板分类: 用 A 预测 pose 与 tpl/ref 距离
        for ftag, use in (('all', np.ones(len(P), bool)), ('top50%dA', None)):
            pass
        # 文件级: 对每帧计算与各动作 tpl 的距离 / 与 stand 距离, 取最小
        acts_all = sorted(set(aa for (sj, aa) in tpl_.keys()))
        for mode in ('frame_meanP', 'frame_meanP_active', 'rest_vs_action'):
            correct = 0; total = 0; details = []
            for fh in sorted(set(src.tolist())):
                m = np.where(src == fh)[0]
                sj = int(S[m[0]]); gt = act[m[0]]
                Pm = P[m]
                if mode == 'frame_meanP':
                    # 先算每帧最近模板, 再取多数
                    votes = []
                    for i in m:
                        best = None
                        for aa in acts_all:
                            if (sj, aa) not in tpl_:
                                continue
                            d = np.linalg.norm(P[i] - tpl_[(sj, aa)], axis=-1)
                            # 只比较活跃关节: 用 pose 距离整体
                            sc = d.mean()
                            if best is None or sc < best[0]:
                                best = (sc, aa)
                        votes.append(best[1])
                    pred = max(set(votes), key=votes.count)
                elif mode == 'frame_meanP_active':
                    sel = m[core[m]]
                    if len(sel) == 0:
                        sel = m
                    votes = []
                    for i in sel:
                        best = None
                        for aa in acts_all:
                            if (sj, aa) not in tpl_:
                                continue
                            sc = np.linalg.norm(P[i] - tpl_[(sj, aa)], axis=-1).mean()
                            if best is None or sc < best[0]:
                                best = (sc, aa)
                        votes.append(best[1])
                    pred = max(set(votes), key=votes.count)
                else:
                    # rest_vs_action: 帧级判断 A-pose 更接近 stand 还是某个动作模板
                    votes = []
                    for i in m:
                        d_stand = np.linalg.norm(P[i] - rest_[(sj, 'stand')], axis=-1).mean()
                        best = None
                        for aa in acts_all:
                            if (sj, aa) not in tpl_:
                                continue
                            sc = np.linalg.norm(P[i] - tpl_[(sj, aa)], axis=-1).mean()
                            if best is None or sc < best[0]:
                                best = (sc, aa)
                        votes.append(best[1] if best[0] < d_stand else 'stand')
                    pred = max(set(votes), key=votes.count)
                total += 1
                correct += (pred == gt or (gt == 'stand' and pred == 'stand'))
                details.append((fh, sj, gt, pred))
            print('  %s file accuracy %.3f (%d/%d)' % (mode, correct / total, correct, total))
            if mode == 'frame_meanP':
                for fh, sj, gt, pred in details:
                    if gt in ('left_and_right_walk', 'front_walk', 'lie', 'both_lift', 'squat') or pred != gt:
                        print('      %-28s s%d gt=%-20s pred=%s' % (fh, sj, gt, pred))


if __name__ == '__main__':
    main()
