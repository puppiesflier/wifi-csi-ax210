"""A1 与 P1 预测融合: 检验互补性.

融合: P(w) = w*A1 + (1-w)*P1, w in {0,.25,.5,.75,1}; 另测 A1+A3 平均.
val 选 w (PCK 最高), test 仅报告; raw 与后处理 (平滑 k=7 + 对称补全) 两口径.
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

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
WS = [0.0, 0.25, 0.5, 0.75, 1.0]
FOCUS = ['both_lift', 'squat', 'lie', 'left_and_right_walk']


def load_model(ddir):
    ck = torch.load(osp.join(ddir, 'best_pose_model.pth'), map_location='cpu',
                    weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep)
    model.load_state_dict(ck['state_dict']); model.eval()
    return model, prep


def post(d, P):
    Ps = AP.smooth_files(P, d['files'], d['frames'], 7)
    Q, _ = AP.symmetry_fill(Ps, d['M'])
    return Q.astype('float32')


def fmt(r):
    return 'PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
        r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'])


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train_recs, val_recs, test_recs = T.split_file_level(recs, seed=42)

    m_a1, prep_a1 = load_model(osp.join(RES, 'wiflow_ax210_new_file_P1_A1'))
    m_a3, prep_a3 = load_model(osp.join(RES, 'wiflow_ax210_new_file_P1_A3'))

    data = {}
    for split, rr in (('val', val_recs), ('test', test_recs)):
        z = np.load(osp.join(RES, 'preds_%s_P1.npz' % split), allow_pickle=True)
        d = dict(P1=z['pred'].astype('float32'), Y=z['Y'].astype('float32'),
                 M=z['mask'].astype(bool), files=np.array([str(x) for x in z['src']], dtype=object),
                 frames=z['frame'].astype(int), S=z['subject'].astype(int),
                 acts=np.array([str(x) for x in z['action']], dtype=object))
        da = E1.predict_split(m_a1, rr, prep_a1)
        d3 = E1.predict_split(m_a3, rr, prep_a3)
        assert (da['files'] == d['files']).all() and (da['frames'] == d['frames']).all()
        assert (d3['files'] == d['files']).all() and (d3['frames'] == d['frames']).all()
        d['A1'] = da['P'].astype('float32'); d['A3'] = d3['P'].astype('float32')
        data[split] = d

    res = {}
    for split in ('val', 'test'):
        d = data[split]
        print('\n===== %s =====' % split, flush=True)
        rows = {}
        for w in WS:
            P = w * d['A1'] + (1 - w) * d['P1']
            raw = M.eval_combined(P, d['Y'], d['M'], d['S'], REF)
            pp = M.eval_combined(post(d, P), d['Y'], d['M'], d['S'], REF)
            rows['w=%.2f' % w] = dict(raw=raw, post=pp)
            print('  w=%.2f raw  %s' % (w, fmt(raw)), flush=True)
            print('  w=%.2f post %s' % (w, fmt(pp)), flush=True)
        # A1+A3 平均
        P = 0.5 * d['A1'] + 0.5 * d['A3']
        raw = M.eval_combined(P, d['Y'], d['M'], d['S'], REF)
        pp = M.eval_combined(post(d, P), d['Y'], d['M'], d['S'], REF)
        rows['A1+A3'] = dict(raw=raw, post=pp)
        print('  A1+A3 raw  %s' % fmt(raw), flush=True)
        print('  A1+A3 post %s' % fmt(pp), flush=True)
        res[split] = rows
        if split == 'test':
            # 逐动作: P1, A1, 最优 w 待定 -> 这里打印 w=0.5 与 A1+A3
            print('\n  test 逐动作 post (P1 / A1 / w=0.5):', flush=True)
            for a in FOCUS:
                ma = d['acts'] == a
                r_p1 = M.eval_combined(post(d, d['P1'])[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                r_a1 = M.eval_combined(post(d, d['A1'])[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                Pm = 0.5 * d['A1'] + 0.5 * d['P1']
                r_m = M.eval_combined(post(d, Pm)[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                print('    %-20s P1 %.3f/%.1f°  A1 %.3f/%.1f°  w0.5 %.3f/%.1f°' % (
                    a, r_p1['pck'], r_p1['ang'], r_a1['pck'], r_a1['ang'],
                    r_m['pck'], r_m['ang']), flush=True)

    with open(osp.join(RES, 'setting1_A_v2_fusion.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 setting1_A_v2_fusion.json', flush=True)


if __name__ == '__main__':
    main()
