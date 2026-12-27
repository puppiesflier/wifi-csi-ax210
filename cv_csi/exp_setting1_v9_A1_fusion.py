"""模板路线 v9 与回归 A1 的融合验证.

策略:
  - v9 / A1 单独
  - 固定混合 P = a*v9 + (1-a)*A1, a in {0.25, 0.5, 0.75}
  - 活跃门控混合: 非活跃窗用 v9, 活跃窗用 a*v9+(1-a)*A1 (a=0/0.5/0.75)
val 选优, test 仅报告; raw 与 A 组后处理 (平滑 k=7 + 对称补全) 两口径.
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
FOCUS = ['both_lift', 'squat', 'lie', 'left_and_right_walk']


def post(P, files, frames, M_):
    Ps = AP.smooth_files(P, files, frames, 7)
    Q, _ = AP.symmetry_fill(Ps, M_)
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

    ck = torch.load(osp.join(RES, 'wiflow_ax210_new_file_P1_A1', 'best_pose_model.pth'),
                    map_location='cpu', weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep)
    model.load_state_dict(ck['state_dict']); model.eval()

    vz = np.load(osp.join(RES, 'setting1_v9_final_preds.npz'), allow_pickle=True)
    az = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)

    data = {}
    for split, rr in (('val', val_recs), ('test', test_recs)):
        d = E1.predict_split(model, rr, prep)
        suf = '_val' if split == 'val' else ''
        V = vz['P' + suf].astype('float32')
        Yv, Mv = vz['Y' + suf].astype('float32'), vz['M' + suf].astype(bool)
        vf = np.array([str(x) for x in vz['f' + suf]], dtype=object)
        ve = vz['e' + suf].astype(int)
        actv = az['active' + suf].astype(bool)
        af = np.array([str(x) for x in az['f' + suf]], dtype=object)
        ae = az['e' + suf].astype(int)
        # 对齐: 以 A1 (ds) 顺序为准, 映射 v9
        vmap = {(f, int(e)): i for i, (f, e) in enumerate(zip(vf, ve))}
        amap = {(f, int(e)): i for i, (f, e) in enumerate(zip(af, ae))}
        idx_v = np.array([vmap[(f, int(e))] for f, e in zip(d['files'], d['frames'])])
        idx_a = np.array([amap[(f, int(e))] for f, e in zip(d['files'], d['frames'])])
        assert np.allclose(V[idx_v], vz['P' + suf]) and len(vf) == len(d['files'])
        assert np.abs(Yv[idx_v] - d['Y']).max() < 1e-6
        assert (Mv[idx_v] == d['M']).all()
        data[split] = dict(V=V[idx_v], A1=d['P'].astype('float32'), act=actv[idx_a],
                           Y=d['Y'], M=d['M'], S=d['S'], files=d['files'],
                           frames=d['frames'], acts=d['acts'])
        print('%s: n=%d 活跃窗 %d' % (split, len(V), int(actv[idx_a].sum())), flush=True)

    res = {}
    for split in ('val', 'test'):
        d = data[split]
        print('\n===== %s =====' % split, flush=True)
        rows = {}
        cands = [('v9', d['V']), ('A1', d['A1'])]
        for a in (0.25, 0.5, 0.75):
            cands.append(('mix a=%.2f' % a, a * d['V'] + (1 - a) * d['A1']))
        for a in (0.0, 0.5, 0.75):
            P = a * d['V'] + (1 - a) * d['A1']
            P = np.where(d['act'][:, None, None], P, d['V'])
            cands.append(('gate a=%.2f' % a, P))
        for nm, P in cands:
            raw = M.eval_combined(P, d['Y'], d['M'], d['S'], REF)
            Q = post(P, d['files'], d['frames'], d['M'])
            pp = M.eval_combined(Q, d['Y'], d['M'], d['S'], REF)
            rows[nm] = dict(raw=raw, post=pp)
            print('  %-12s raw  %s' % (nm, fmt(raw)), flush=True)
            print('  %-12s post %s' % (nm, fmt(pp)), flush=True)
        res[split] = rows
        if split == 'test':
            for nm in ('v9', 'A1', 'mix a=0.50', 'mix a=0.75', 'gate a=0.00', 'gate a=0.50'):
                P = dict(cands)[nm]
                Q = post(P, d['files'], d['frames'], d['M'])
                s = []
                for a in FOCUS:
                    ma = d['acts'] == a
                    ra = M.eval_combined(Q[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                    s.append('%s %.3f/%.1f°' % (a, ra['pck'], ra['ang']))
                print('  逐动作 %-12s %s' % (nm, ' | '.join(s)), flush=True)

    with open(osp.join(RES, 'setting1_v9_A1_fusion.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 setting1_v9_A1_fusion.json', flush=True)


if __name__ == '__main__':
    main()
