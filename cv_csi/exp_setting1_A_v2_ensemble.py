"""A1 多 seed 集成评估 (seed 42 + s0/s1/s2, 同一官方划分).

逐模型单独评估 + 4 模型平均集成 + 集成与 P1 按 w=0.75 融合; raw 与后处理两口径.
输出 results/setting1_A_v2_ensemble.json / .log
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
DIRS = [('A1(seed42)', osp.join(RES, 'wiflow_ax210_new_file_P1_A1')),
        ('A1_s0', osp.join(RES, 'wiflow_ax210_new_file_A1_s0')),
        ('A1_s1', osp.join(RES, 'wiflow_ax210_new_file_A1_s1')),
        ('A1_s2', osp.join(RES, 'wiflow_ax210_new_file_A1_s2'))]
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

    models = []
    for nm, d in DIRS:
        p = osp.join(d, 'best_pose_model.pth')
        if not osp.exists(p):
            print('[skip] %s 无权重' % nm, flush=True); continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = E1.build(ck['preprocessing'])
        m.load_state_dict(ck['state_dict']); m.eval()
        print('%s best_epoch=%s' % (nm, ck.get('best_epoch')), flush=True)
        models.append((nm, m, ck['preprocessing']))

    data = {}
    for split, rr in (('val', val_recs), ('test', test_recs)):
        d = None
        Ps = {}
        for nm, m, prep in models:
            x = E1.predict_split(m, rr, prep)
            if d is None:
                d = dict(Y=x['Y'], M=x['M'], S=x['S'], files=x['files'],
                         frames=x['frames'], acts=x['acts'])
            assert (x['files'] == d['files']).all() and (x['frames'] == d['frames']).all()
            Ps[nm] = x['P'].astype('float32')
        d['P'] = Ps
        # P1 预测 (同一窗口顺序)
        z = np.load(osp.join(RES, 'preds_%s_P1.npz' % split), allow_pickle=True)
        assert (np.array([str(v) for v in z['src']], dtype=object) == d['files']).all()
        d['P1'] = z['pred'].astype('float32')
        data[split] = d

    res = {}
    for split in ('val', 'test'):
        d = data[split]
        print('\n===== %s =====' % split, flush=True)
        rows = {}
        cands = [(nm, d['P'][nm]) for nm, _, _ in models]
        ens = np.mean([d['P'][nm] for nm, _, _ in models], axis=0).astype('float32')
        cands.append(('ENS(%d)' % len(models), ens))
        for w in (0.5, 0.75):
            cands.append(('ENS+P1 w=%.2f' % w, w * ens + (1 - w) * d['P1']))
        for nm, P in cands:
            raw = M.eval_combined(P, d['Y'], d['M'], d['S'], REF)
            Q = post(P, d['files'], d['frames'], d['M'])
            pp = M.eval_combined(Q, d['Y'], d['M'], d['S'], REF)
            rows[nm] = dict(raw=raw, post=pp)
            print('  %-16s raw  %s' % (nm, fmt(raw)), flush=True)
            print('  %-16s post %s' % (nm, fmt(pp)), flush=True)
        res[split] = rows
        if split == 'test':
            for nm, P in (('A1(seed42)', d['P']['A1(seed42)']),
                          ('ENS', ens), ('ENS+P1 w=0.75', 0.75 * ens + 0.25 * d['P1'])):
                Q = post(P, d['files'], d['frames'], d['M'])
                s = []
                for a in FOCUS:
                    ma = d['acts'] == a
                    ra = M.eval_combined(Q[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                    s.append('%s %.3f/%.1f°' % (a, ra['pck'], ra['ang']))
                print('  逐动作 %-16s %s' % (nm, ' | '.join(s)), flush=True)
            np.savez_compressed(osp.join(RES, 'preds_test_A1_ens.npz'),
                                pred=ens, Y=d['Y'], mask=d['M'], src=d['files'],
                                frame=d['frames'], subject=d['S'], action=d['acts'])

    with open(osp.join(RES, 'setting1_A_v2_ensemble.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 setting1_A_v2_ensemble.json', flush=True)


if __name__ == '__main__':
    main()
