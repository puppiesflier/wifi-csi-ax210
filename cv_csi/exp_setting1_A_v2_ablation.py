"""A 组 P1 消融评估: 对比基线 / P1 / A1(仅角度) / A2(仅分块采样) / A3(仅时序).

输出: 总体 raw+后处理, 逐动作 PCK/角误差, 重点动作 (both_lift, squat, lie, lr_walk),
保存 results/setting1_A_v2_ablation.json.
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
DIRS = [('A组基线', osp.join(RES, 'wiflow_ax210_new_file_boneonly')),
        ('P1 角度+时序', osp.join(RES, 'wiflow_ax210_new_file_P1')),
        ('A1 仅角度', osp.join(RES, 'wiflow_ax210_new_file_P1_A1')),
        ('A2 仅分块采样', osp.join(RES, 'wiflow_ax210_new_file_P1_A2')),
        ('A3 仅时序', osp.join(RES, 'wiflow_ax210_new_file_P1_A3')),
        ('A1+对称先验', osp.join(RES, 'wiflow_ax210_new_file_A1_sym'))]
K = 7
FOCUS = ['both_lift', 'squat', 'lie', 'left_and_right_walk']


def fmt(r):
    return 'PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
        r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'])


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train_recs, val_recs, test_recs = T.split_file_level(recs, seed=42)
    out = {}
    only = set(sys.argv[1:])
    for name, ddir in DIRS:
        if only and name not in only:
            continue
        if not osp.exists(osp.join(ddir, 'best_pose_model.pth')):
            print('[skip] %s (无权重)' % name, flush=True)
            continue
        ck = torch.load(osp.join(ddir, 'best_pose_model.pth'), map_location='cpu',
                        weights_only=False)
        prep = ck['preprocessing']
        model = E1.build(prep)
        model.load_state_dict(ck['state_dict']); model.eval()
        print('\n=========== %s (ep %s) ===========' % (name, ck.get('best_epoch')), flush=True)
        rec = {}
        for split, rr in (('val', val_recs), ('test', test_recs)):
            d = E1.predict_split(model, rr, prep)
            raw = M.eval_combined(d['P'], d['Y'], d['M'], d['S'], REF)
            Q = E1.post(d)
            pp = M.eval_combined(Q, d['Y'], d['M'], d['S'], REF)
            print('  %-4s raw  %s' % (split, fmt(raw)), flush=True)
            print('  %-4s post %s' % (split, fmt(pp)), flush=True)
            rec[split] = dict(raw=raw, post=pp)
            if split == 'test':
                acts = {}
                for a in sorted(set(d['acts'].tolist())):
                    ma = d['acts'] == a
                    ra = M.eval_combined(Q[ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
                    acts[a] = ra
                rec['test_by_action'] = acts
                print('  test 逐动作 (post): ' + ' | '.join(
                    '%s %.3f/%.1f°' % (a, acts[a]['pck'], acts[a]['ang'])
                    for a in FOCUS if a in acts), flush=True)
        out[name] = rec
    jpath = osp.join(RES, 'setting1_A_v2_ablation.json')
    if only and osp.exists(jpath):
        with open(jpath, encoding='utf-8') as fh:
            old = json.load(fh)
        old.update(out); out = old
    with open(jpath, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('\n已保存 setting1_A_v2_ablation.json', flush=True)


if __name__ == '__main__':
    main()
