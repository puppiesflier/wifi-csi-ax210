"""Setting 1 v7 诊断: 简单 CSI 运动能量标量与骨架 core 标签的关系."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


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

    for split_nm, sp in (('val', val), ('test', test)):
        E, D, CORE, ACT, FH, SJ = [], [], [], [], [], []
        for r in sp:
            amp = np.abs(r['csi']).astype('float32')
            n = len(amp)
            # 逐帧运动能量: 相邻帧幅度差 (窗口 5 帧平均)
            dif = np.abs(np.diff(amp, axis=0)).mean(1)
            dif = np.concatenate([[dif[0]], dif])
            # 滑动平均 5
            k = 5
            cs = np.concatenate([[0.0], np.cumsum(dif)])
            sm = np.array([(cs[min(n, i + k // 2 + 1)] - cs[max(0, i - k // 2)]) /
                           (min(n, i + k // 2 + 1) - max(0, i - k // 2)) for i in range(n)])
            cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
            d = np.linalg.norm(r['kps'] - REF[r['subject']], axis=-1).max(1)
            for e in range(4, n, 5):
                E.append(sm[e]); D.append(d[e]); CORE.append(bool(cm[e]))
                ACT.append(r['action']); FH.append(r['file']); SJ.append(r['subject'])
        E = np.array(E); D = np.array(D); CORE = np.array(CORE)
        ACT = np.array(ACT); FH = np.array(FH)
        # 文件内归一化
        En = np.zeros_like(E)
        for fh in set(FH.tolist()):
            m = (FH == fh)
            lo, hi = np.quantile(E[m], .1), np.quantile(E[m], .9)
            En[m] = (E[m] - lo) / max(hi - lo, 1e-9)
        print('\n== %s n=%d core=%.2f ==' % (split_nm, len(E), CORE.mean()))
        print('  overall AUROC: raw motion %.4f | file-norm %.4f | skeleton d %.4f' % (
            auroc(E, CORE), auroc(En, CORE), auroc(D, CORE)))
        # 只在动作文件内 (core 非全0全1)
        oo = []
        for fh in sorted(set(FH.tolist())):
            m = (FH == fh)
            if CORE[m].sum() == 0:
                continue
            a_raw = auroc(E[m], CORE[m]); a_n = auroc(En[m], CORE[m])
            oo.append((fh, ACT[m][0], CORE[m].mean(), a_raw, a_n))
        print('  within-file AUROC mean raw %.3f norm %.3f' % (
            np.nanmean([x[3] for x in oo]), np.nanmean([x[4] for x in oo])))
        for x in oo:
            print('    %-28s %-20s core %.2f raw %.3f norm %.3f' % x)
        # 骨架 d 与 motion 的相关 (逐文件)
        cors = []
        for fh in sorted(set(FH.tolist())):
            m = (FH == fh)
            if CORE[m].sum() == 0:
                continue
            c = np.corrcoef(E[m], D[m])[0, 1]
            cors.append(c)
        print('  within-file corr(motion, skeleton d): mean %.3f' % np.nanmean(cors))


if __name__ == '__main__':
    main()
