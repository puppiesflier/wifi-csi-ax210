"""诊断 A 组回归在躺下动作上的错误来源 + 时序平滑/对称性后处理快速验证.

数据: results/wiflow_ax210_new_file_boneonly/preds_test.npz (test 653 窗)
      results/preds_val_A_group.npz (val 507 窗)
只做分析 (val 选, test 报), 不重训.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def load_preds(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def frame_pck(P, Y, M_):
    dist = np.linalg.norm(P - Y, axis=-1)
    scale = np.linalg.norm(Y[:, 2] - Y[:, 12], axis=-1)
    elig = M_[:, 2] & M_[:, 12] & (scale > .05)
    hit = (dist <= 0.2 * scale[:, None]) & M_ & elig[:, None]
    return hit.sum(1) / np.maximum((M_ & elig[:, None]).sum(1), 1)


def leg_angles(pose, mask):
    """返回左右膝角、左右髋角 (度)."""
    pa, pok = T.joint_angles(pose[None], mask[None])
    names = [n for n, _, _, _ in T.ANGLE_TRIPLES] + [n for n, _, _, _ in T.ORIENT_DEFS]
    idx = {n: i for i, n in enumerate(names)}
    return {n: float(pa[0, idx[n]]) if pok[0, idx[n]] else float('nan')
            for n in ('R膝屈曲', 'L膝屈曲', 'R髋张开', 'L髋张开', '躯干倾角')}


def smooth_files(P, files, k):
    """文件内按时间顺序对预测做滑动平均 (居中)."""
    out = P.copy()
    for fh in np.unique(files):
        ii = np.flatnonzero(files == fh)
        o = ii[np.argsort(ii)]  # 已是时间顺序
        seg = P[o]
        cs = np.concatenate([np.zeros((1, 15, 2), seg.dtype), np.cumsum(seg, 0)], 0)
        half = k // 2
        for j in range(len(o)):
            lo = max(0, j - half); hi = min(len(o), j + half + 1)
            out[o[j]] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}

    for split, path in (('val', osp.join(RES, 'preds_val_A_group.npz')),
                        ('test', osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'))):
        z = load_preds(path)
        P, S = z['pred'], z['subject']
        files = np.array([str(x) for x in z['src']], dtype=object)
        frames = z['frame'].astype(int)
        if 'Y' in z:
            Y, M_ = z['Y'], z['mask']
            acts = np.array([str(x) for x in z['action']], dtype=object)
        else:
            Y = np.stack([rmap[f]['kps'][int(e)] for f, e in zip(files, frames)]).astype('float32')
            M_ = np.stack([rmap[f]['label_mask'][int(e)] for f, e in zip(files, frames)])
            acts = np.array([rmap[f]['action'] for f in files], dtype=object)
        r = M.eval_combined(P, Y, M_, S, REF)
        print('\n===== %s: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f =====' % (
            split, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']), flush=True)

        # ---- 躺姿文件逐窗诊断 ----
        for fh in sorted(set(files[acts == 'lie'].tolist())):
            m = files == fh
            pck = frame_pck(P[m], Y[m], M_[m])
            devT = np.linalg.norm(Y[m] - REF[int(S[m][0])], axis=-1).mean(1)
            devP = np.linalg.norm(P[m] - REF[int(S[m][0])], axis=-1).mean(1)
            print('\n  lie 文件 %s (n=%d): 逐窗 PCK 均值 %.3f, PCK<0.5 窗口 %d/%d' % (
                fh, m.sum(), pck.mean(), int((pck < 0.5).sum()), len(pck)))
            bad = np.argsort(pck)[:10]
            print('  最差 10 窗: idx frame PCK devT devP | 真值膝(R/L) 预测膝(R/L) 预测髋(R/L)')
            for j in bad:
                ta = leg_angles(Y[m][j], M_[m][j])
                pa = leg_angles(P[m][j], M_[m][j])
                print('    %3d f%3d %.2f %.3f %.3f | T %.0f/%.0f P %.0f/%.0f Phip %.0f/%.0f' % (
                    j, int(frames[m][j]), pck[j], devT[j], devP[j],
                    ta['R膝屈曲'], ta['L膝屈曲'], pa['R膝屈曲'], pa['L膝屈曲'],
                    pa['R髋张开'], pa['L髋张开']))
            # 时序: 前中后段
            n = len(pck)
            for a, b, nm in ((0, n // 3, '前1/3'), (n // 3, 2 * n // 3, '中1/3'), (2 * n // 3, n, '后1/3')):
                if b > a:
                    print('    %s: PCK %.3f devT %.3f devP %.3f' % (
                        nm, pck[a:b].mean(), devT[a:b].mean(), devP[a:b].mean()))
        # ---- 时序平滑 (val/test) ----
        print('  时序平滑 (文件内滑动平均):')
        for k in (3, 5, 7, 9, 13):
            Ps = smooth_files(P, files, k)
            rs = M.eval_combined(Ps, Y, M_, S, REF)
            print('    k=%2d PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
                k, rs['pck'], rs['mpjpe'], rs['ang'], rs['ang_all'], rs['e1'], rs['e3']))
        # 只对 lie 文件平滑
        for k in (5, 9):
            Ps = P.copy()
            for fh in set(files[acts == 'lie'].tolist()):
                m = files == fh
                Ps[m] = smooth_files(P[m], files[m], k)
            rs = M.eval_combined(Ps, Y, M_, S, REF)
            print('    lie-only k=%d PCK %.4f angA %.2f angAll %.2f' % (k, rs['pck'], rs['ang'], rs['ang_all']))


if __name__ == '__main__':
    main()
