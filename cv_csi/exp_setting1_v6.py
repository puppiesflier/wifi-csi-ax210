"""Setting 1 优化 v6 (方案第2步补充): 文件内相对特征 (原始 576 + 相对文件静息中位数的 delta 576 = 1152).

动机:
    v4/v5 的活跃门控 AUROC 仅 ~0.67-0.70, 跨文件采集基线差异导致部分文件 pa 整体偏小/偏大;
    用同文件所有窗口特征的中位数 (≈静息/站姿基线) 做中心化, 保留绝对特征的同时显式给出
    "相对该文件静息态的变化量", 帮助活跃检测与动作识别 (与 v2 的 z-score 不同: z-score 是除以 std 且丢弃原始尺度).
模型/标签/模板/解码全部沿用 v4 核心帧方案, 只换特征.
用法:
    python exp_setting1_v6.py --stage train_val
    python exp_setting1_v6.py --stage train_test
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
PROB_VAL = osp.join(RES, 'setting1_v6_val_probs.npz')
PROB_TE = osp.join(RES, 'setting1_v6_test_probs.npz')


def build_feats_v6(recs, REF, stride=1):
    X, y, f, e_idx, subj, actv, core = [], [], [], [], [], [], []
    for r in recs:
        amp = np.abs(r['csi']).astype('float32')
        n = len(amp)
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        F = []
        for st in range(0, n - 20 + 1, stride):
            seg = amp[st:st + 20]
            F.append(np.concatenate([seg.mean(0), seg.std(0),
                                     np.abs(np.diff(seg, axis=0)).mean(0)]))
        F = np.stack(F).astype('float32')
        med = np.median(F, axis=0)
        X.append(np.concatenate([F, F - med[None]], 1))
        for st in range(0, n - 20 + 1, stride):
            y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
            subj.append(r['subject']); actv.append(bool(cm[st + 19]))
            core.append(bool(cm[st + 19]))
    return (np.concatenate(X, 0), np.array(y), np.array(f), np.array(e_idx),
            np.array(subj), np.array(actv), np.array(core))


def train_and_dump(train_recs, eval_recs, REF, out_prob, seeds=(0, 1, 2)):
    FEAT_TR = build_feats_v6(train_recs, REF, stride=1)
    models = {}
    for subj in (1, 2, 3):
        models[subj] = V4.train_per_subject_v4(train_recs, subj, FEAT_TR, REF, seeds=seeds,
                                               hidden=(256, 64), dropout=0.3, epochs=40)
        print('  trained subj%d (%d seeds)' % (subj, len(seeds)), flush=True)
    FEAT_EV = build_feats_v6(eval_recs, REF, stride=1)
    X, y, f, e, s, actv, core = FEAT_EV
    out = dict(f=f, e=e, y=y, s=s, actv=actv.astype('int8'), core=core.astype('int8'))
    for subj in (1, 2, 3):
        mk = (s == subj)
        if mk.sum() == 0:
            continue
        p12, pa, p11 = V2.predict_model(models[subj], X[mk], s[mk], None)
        out['pa_%d' % subj] = pa.astype('float32')
        out['p11_%d' % subj] = p11.astype('float32')
        out['acts11_%d' % subj] = np.array(models[subj]['acts11'])
    np.savez_compressed(out_prob, **out)
    print('saved', out_prob, 'n windows', len(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train_val', 'train_test'])
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    if args.stage == 'train_val':
        train_and_dump(train, val, REF, PROB_VAL, seeds=tuple(range(args.seeds)))
    else:
        train_and_dump(train + val, test, REF, PROB_TE, seeds=tuple(range(args.seeds)))


if __name__ == '__main__':
    main()
