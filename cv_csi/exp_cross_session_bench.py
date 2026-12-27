"""A. 跨场次基准: 用 new_tata (2026-12-16) 训练的 A 组回归 评估 tata (2026-12-14).

同一批 3 受试者、12 动作、192 维、同设备; tata = 另一个 session.
输出: 总体 / 逐动作 / 逐文件 PCK@20, MPJPE, 活跃角, 全部角, E1, E3 (raw 与后处理 k=31 两口径).
参照: 同场次 new_tata test 后处理 PCK 0.8131 / E1 0.554; 今晚新 session 7 文件 E1 0.08~0.12.
"""
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_A_postproc as AP     # noqa: E402
import exp_setting1_A_v2_eval as E1      # noqa: E402
import exp_test_session_reg as R         # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
TATA = r'D:\WiFi-CSI\cv_csi\tata'
RES = r'D:\WiFi-CSI\results'
A_DIR = osp.join(RES, 'wiflow_ax210_new_file_boneonly')
KS = 31


def fmt(m):
    return 'PCK %.4f  MPE %.4f  角A %5.2f  角All %5.2f  E1 %.3f  E3 %.3f' % (
        m['pck'], m['mpjpe'], m['ang'], m['ang_all'], m['e1'], m['e3'])


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    tr_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(tr_recs); M.REF = REF
    tata_recs = T.load_records(TATA)
    print('tata 文件 %d (subject: %s)' % (
        len(tata_recs), {s: sum(1 for r in tata_recs if r['subject'] == s) for s in (1, 2, 3)}), flush=True)
    ck = torch.load(osp.join(A_DIR, 'best_pose_model.pth'), map_location='cpu', weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep); model.load_state_dict(ck['state_dict']); model.eval()
    print('模型: A组 boneonly (new_tata 训练, best_epoch=%s)' % ck.get('best_epoch'), flush=True)

    P_raw, P_post, Ys, Ms, Ss, As, Fs = [], [], [], [], [], [], []
    files = []
    for r in tata_recs:
        raw, Q = R.predict_record(model, prep, r)
        n = len(r['csi'])
        mv = np.arange(n) >= T.WINDOW - 1
        P_raw.append(raw[mv]); P_post.append(Q[mv])
        Ys.append(r['kps'][mv]); Ms.append(r['label_mask'][mv])
        Ss.append(np.full(int(mv.sum()), r['subject']))
        As.append(np.array([r['action']] * int(mv.sum()), dtype=object))
        Fs.append(np.array([r['file']] * int(mv.sum()), dtype=object))
        files.append((r, mv))
    def cat(x):
        return np.concatenate(x, 0)
    P_raw, P_post, Ys, Ms, Ss, As, Fs = map(cat, (P_raw, P_post, Ys, Ms, Ss, As, Fs))
    out = {}
    for tag, P in (('raw', P_raw), ('post', P_post)):
        m = M.eval_combined(P, Ys, Ms, Ss, REF)
        out[tag] = m
        print('\n===== tata 跨场次 (%s) =====' % tag, flush=True)
        print('  总体: ' + fmt(m), flush=True)
        if tag == 'post':
            print('  逐动作:', flush=True)
            acts = {}
            for a in sorted(set(As.tolist())):
                ma = As == a
                if ma.sum() == 0:
                    continue
                ra = M.eval_combined(P[ma], Ys[ma], Ms[ma], Ss[ma], REF)
                acts[a] = ra
                print('    %-22s n=%4d  PCK %.4f  MPE %.4f  角A %5.2f  角All %5.2f  E1 %.3f  E3 %.3f' % (
                    a, int(ma.sum()), ra['pck'], ra['mpjpe'], ra['ang'], ra['ang_all'], ra['e1'], ra['e3']), flush=True)
            out['per_action'] = acts
            # 偏离幅度
            ref = np.stack([REF[int(s)] for s in Ss])
            dp = np.linalg.norm(P - ref, axis=-1)[Ms].mean()
            dt = np.linalg.norm(Ys - ref, axis=-1)[Ms].mean()
            print('  平均偏离 (预测/真值): %.4f / %.4f' % (dp, dt), flush=True)
            out['dev_pred'] = float(dp); out['dev_true'] = float(dt)
            np.savez_compressed(osp.join(RES, 'cross_session_tata_preds.npz'),
                                pred=P.astype('float32'), raw=P_raw.astype('float32'), Y=Ys, mask=Ms,
                                subject=Ss, action=As, src=Fs)
    # 逐文件
    print('\n逐文件 (post):', flush=True)
    per_file = {}
    for fh in sorted(set(Fs.tolist())):
        mf = Fs == fh
        r = M.eval_combined(P_post[mf], Ys[mf], Ms[mf], Ss[mf], REF)
        per_file[fh] = r
        print('  %-28s n=%4d  PCK %.3f  E1 %.3f  角A %5.1f' % (
            fh, int(mf.sum()), r['pck'], r['e1'], r['ang']), flush=True)
    out['per_file'] = per_file
    with open(osp.join(RES, 'cross_session_tata_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print('\n已保存 cross_session_tata_results.json', flush=True)


if __name__ == '__main__':
    main()
