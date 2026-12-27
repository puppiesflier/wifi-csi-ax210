"""对比 A1 与 A组基线(boneonly) 在对照视频 9 个片段上的表现 + 幅度校准实验.

目的: 检查"视频里 A1 看起来不如 A组"是否因为角度损失让输出幅度收缩 (E1 下降/更接近站姿).
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
import exp_setting1_A_postproc as AP
import exp_setting1_A_v2_eval as E1
import make_setting1_v4_v7_videos as MV

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
SEG = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
       '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
       '1left_and_right_walk3.npz', '2stand_1.npz']
SCALES = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]


def load_model(d):
    ck = torch.load(osp.join(d, 'best_pose_model.pth'), map_location='cpu', weights_only=False)
    m = E1.build(ck['preprocessing']); m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck['preprocessing']


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    _, val_recs, test_recs = T.split_file_level(recs, seed=42)
    m_a1, prep_a1 = load_model(osp.join(RES, 'wiflow_ax210_new_file_P1_A1'))
    m_b, prep_b = load_model(osp.join(RES, 'wiflow_ax210_new_file_boneonly'))

    # ---------- 1) 视频 9 片段: A组基线 vs A1 (同后处理 k=31 + 对称补全) ----------
    work = MV.build_work()
    # A组基线全帧 (build_work 的 PA_full 是 sel5 插值, 这里用模型自己 stride-1 重算更公平)
    rec_map = {r['file']: r for r in recs}
    seg_recs = [rec_map[fh] for fh in SEG]
    d_a = E1.predict_split(m_a1, seg_recs, prep_a1)
    d_b = E1.predict_split(m_b, seg_recs, prep_b)
    print('%-24s | %-28s | %-28s | 幅度(预测/真值)' % ('文件', 'A组基线 post', 'A1 post'), flush=True)
    print('%-24s | PCK    MPE    幅度/真值      | PCK    MPE    幅度/真值      | 基线 vs A1' % '文件', flush=True)
    rows = []
    for fh in SEG:
        mk = d_a['files'] == fh
        Y, M_, S = d_a['Y'][mk], d_a['M'][mk], d_a['S'][mk]
        fr = d_a['frames'][mk]
        out = {}
        for nm, d in (('base', d_b), ('a1', d_a)):
            mm = d['files'] == fh
            P = d['P'][mm]
            Ps = AP.smooth_files(P, d['files'][mm], d['frames'][mm], 31)
            Q, _ = AP.symmetry_fill(Ps, d['M'][mm])
            r = M.eval_combined(Q, Y, M_, S, REF)
            ref = np.stack([REF[int(s)] for s in S])
            ampP = float(np.linalg.norm(Q - ref, axis=-1)[M_].mean())
            ampT = float(np.linalg.norm(Y - ref, axis=-1)[M_].mean())
            out[nm] = (r, ampP / max(ampT, 1e-9))
        print('%-24s | %.4f %.4f %.2f            | %.4f %.4f %.2f            | %.2f vs %.2f' % (
            fh, out['base'][0]['pck'], out['base'][0]['mpjpe'], out['base'][1],
            out['a1'][0]['pck'], out['a1'][0]['mpjpe'], out['a1'][1],
            out['base'][1], out['a1'][1]), flush=True)

    # ---------- 2) 幅度校准: P' = REF + s*(P-REF), val 选 s ----------
    print('\n幅度校准 P\' = REF + s*(P-REF) (sel5, 后处理 k=7 + 对称补全):', flush=True)
    data = {}
    for split, rr in (('val', val_recs), ('test', test_recs)):
        d = E1.predict_split(m_a1, rr, prep_a1)
        Q = np.zeros_like(d['P'])
        for fh in np.unique(d['files']):
            ii = np.flatnonzero(d['files'] == fh)
            Ps = AP.smooth_files(d['P'][ii], d['files'][ii], d['frames'][ii], 7)
            q, _ = AP.symmetry_fill(Ps, d['M'][ii])
            Q[ii] = q
        data[split] = dict(Q=Q, **{k: d[k] for k in ('Y', 'M', 'S', 'files', 'frames', 'acts')})
    for s in SCALES:
        line = []
        for split in ('val', 'test'):
            d = data[split]
            ref = np.stack([REF[int(x)] for x in d['S']])
            P = ref + s * (d['Q'] - ref)
            r = M.eval_combined(P.astype('float32'), d['Y'], d['M'], d['S'], REF)
            line.append('%s PCK %.4f MPE %.4f 角A %.2f 角All %.2f E1 %.3f E3 %.3f' % (
                split, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
        print('  s=%.1f  %s | %s' % (s, line[0], line[1]), flush=True)
    # 逐动作 (test) 选优 s
    best = None
    for s in SCALES:
        d = data['val']
        ref = np.stack([REF[int(x)] for x in d['S']])
        r = M.eval_combined((ref + s * (d['Q'] - ref)).astype('float32'), d['Y'], d['M'], d['S'], REF)
        if best is None or r['pck'] > best[1]:
            best = (s, r['pck'])
    s = best[0]
    print('\nval 选优 s=%.1f; test 逐动作 (post, 校准):' % s, flush=True)
    d = data['test']
    ref = np.stack([REF[int(x)] for x in d['S']])
    P = (ref + s * (d['Q'] - ref)).astype('float32')
    for a in sorted(set(d['acts'].tolist())):
        ma = d['acts'] == a
        r0 = M.eval_combined(d['Q'][ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        r1 = M.eval_combined(P[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        print('  %-22s PCK %.4f -> %.4f  MPE %.4f -> %.4f  E1 %.3f -> %.3f' % (
            a, r0['pck'], r1['pck'], r0['mpjpe'], r1['mpjpe'], r0['e1'], r1['e1']), flush=True)


if __name__ == '__main__':
    main()
