"""新采集连续 CSI (cv_csi/test) 上的 Setting 1 回归 (A组 boneonly) 推理 + 指标评估.

- 每条录制: 逐帧滑窗 (stride 1) 预测 15 关节 -> P0 后处理 (平滑 k=31 + 遮挡对称补全).
- 有相机真值 (kps/vis) 时: 与真值对比 PCK@20 / MPJPE / 活跃角误差 / 全部角误差 / E1.
- 无动作标签: 用真值/预测相对站立参考的偏离量检查动作时间段.
"""
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_A_postproc as AP     # noqa: E402
import exp_setting1_A_v2_eval as E1      # noqa: E402

TEST_DIR = r'D:\WiFi-CSI\cv_csi\test'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
A_DIR = osp.join(RES, 'wiflow_ax210_new_file_boneonly')
KS = 31


def load_new_records():
    recs = []
    for d in sorted(glob.glob(osp.join(TEST_DIR, '*'))):
        if not osp.isdir(d):
            continue
        name = osp.basename(d)
        p = sorted(glob.glob(osp.join(d, '*.npz')))
        if not p:
            continue
        z = np.load(p[0], allow_pickle=True)
        csi = np.asarray(z['csi'], dtype=np.float32)
        ts = np.asarray(z['ts'], dtype=np.float64)
        kps = np.asarray(z['kps'], dtype=np.float32)
        vis = np.asarray(z['vis'], dtype=np.float32)
        n = len(ts)
        if len(kps) < n:
            pad = n - len(kps)
            kps = np.concatenate([kps, np.repeat(kps[-1:], pad, 0)], 0)
            vis = np.concatenate([vis, np.repeat(vis[-1:], pad, 0)], 0)
        kps, vis = kps[:n], vis[:n]
        rec = dict(csi=csi, ts=ts, vis=vis, original_kps=kps.copy(),
                   file=name, subject=int(name[0]), action=name)
        rec['kps'], rec['label_mask'], _ = T.canonicalize_pose(kps, vis)
        recs.append(rec)
    return recs


def predict_record(model, prep, r):
    csi = r['csi']
    feat = T.make_feature(csi, 'ampdiff', 'perlink')          # (T, 384)
    feat_d = T.make_feature(csi, 'diff', 'perlink')           # (T, 192)
    n = len(csi)
    ends = np.arange(T.WINDOW - 1, n)
    xs1 = np.stack([((feat[e - 19:e + 1] - prep['csi_mean']) / prep['csi_std']).T for e in ends])
    p2 = prep['prep_diff']
    xs2 = np.stack([((feat_d[e - 19:e + 1] - p2['csi_mean']) / p2['csi_std']).T for e in ends])
    P = []
    with torch.no_grad():
        for i in range(0, len(ends), 128):
            x1 = torch.from_numpy(xs1[i:i + 128].astype('float32'))
            x2 = torch.from_numpy(xs2[i:i + 128].astype('float32'))
            P.append(model(x1, x2).cpu().numpy())
    P = np.concatenate(P, 0).astype('float32')
    full = np.zeros((n, 15, 2), dtype='float32')
    full[ends] = P
    # 前 19 帧用首帧预测填充 (仅供画图/对齐)
    full[:T.WINDOW - 1] = P[0]
    Ps = AP.smooth_files(full, np.array([r['file']] * n, dtype=object), np.arange(n), KS)
    Q, _ = AP.symmetry_fill(Ps, r['label_mask'])
    return full, Q.astype('float32')


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = load_new_records()
    # 训练集站立参考
    tr_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(tr_recs); M.REF = REF
    print('训练站立参考均值偏离: ' + ', '.join('%d %.4f' % (k, 0.0) for k in sorted(REF)), flush=True)

    model_dir = sys.argv[1] if len(sys.argv) > 1 else A_DIR
    tag = sys.argv[2] if len(sys.argv) > 2 else ''
    ck = torch.load(osp.join(model_dir, 'best_pose_model.pth'), map_location='cpu', weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep)
    model.load_state_dict(ck['state_dict']); model.eval()
    print('模型: %s (best_epoch=%s)' % (model_dir, ck.get('best_epoch')), flush=True)

    res = {}
    for r in recs:
        raw, Q = predict_record(model, prep, r)
        n = len(r['csi'])
        Y, Mm = r['kps'], r['label_mask']
        S = np.full(n, r['subject'])
        ref = REF[r['subject']]
        # 真值/预测相对站立参考的偏离幅度
        dT = np.linalg.norm(Y - ref, axis=-1)[Mm]
        ok = np.isfinite(Q).all(axis=(1, 2))
        mv = np.arange(n) >= T.WINDOW - 1
        ev = Mm & mv[:, None]
        rep = '%s T=%d' % (r['file'], n)
        # 评估: 仅最后 n-19 帧有效 (前 19 帧是填充)
        y_e, m_e, p_e, s_e = Y[mv], Mm[mv], Q[mv], S[mv]
        m_ = M.eval_combined(p_e, y_e, m_e, s_e, REF)
        rep += '  PCK %.4f  MPE %.4f  角A %5.2f  角All %5.2f  E1 %.3f  E3 %.3f' % (
            m_['pck'], m_['mpjpe'], m_['ang'], m_['ang_all'], m_['e1'], m_['e3'])
        print(rep, flush=True)
        # 每 5s 的活动概况 (真值偏离 vs 预测偏离)
        bins = []
        for t0 in range(0, n, 100):
            t1 = min(n, t0 + 100)
            sel = np.arange(t0, t1); sel = sel[sel >= T.WINDOW - 1]
            if len(sel) == 0:
                continue
            dt = np.linalg.norm(Y[sel] - ref, axis=-1)[Mm[sel]].mean()
            dp = np.linalg.norm(Q[sel] - ref, axis=-1)[Mm[sel]].mean()
            bins.append('%.1f:%.3f/%.3f' % (t0 / 20.0, dt, dp))
        print('   5s段 真值/预测偏离: ' + ' '.join(bins), flush=True)
        res[r['file']] = dict(n=n, metrics=m_,
                              dev_bins={('%.1f' % (t0 / 20.0)): [float(np.linalg.norm(Y[t0:min(n, t0 + 100)] - ref, axis=-1)[Mm[t0:min(n, t0 + 100)]].mean()),
                                                                 float(np.linalg.norm(Q[t0:min(n, t0 + 100)] - ref, axis=-1)[Mm[t0:min(n, t0 + 100)]].mean())]
                                        for t0 in range(T.WINDOW - 1, n, 100)})
        np.savez_compressed(osp.join(RES, 'test_session_pred%s_%s.npz' % (
            ('_' + tag) if tag else '', r['file'])),
                            pred=Q, raw=raw, Y=Y, mask=Mm, ts=r['ts'])
    with open(osp.join(RES, 'test_session_reg_results%s.json' % (('_' + tag) if tag else '')),
              'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 test_session_reg_results%s.json' % (('_' + tag) if tag else ''), flush=True)


if __name__ == '__main__':
    main()
