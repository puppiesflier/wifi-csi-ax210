"""从已保存的 checkpoint 直接算 E4b (辅助头输出的动静 AUROC), 不重训。

为什么单独一个脚本:
    E4b 的假设是"双分支方案 E4 只有 0.137 但 val 有 0.99, 说明模型知道
    动没动、只是没体现在骨架输出上"。验证这个假设本来要重训 1.5 小时,
    但 E4b 只需要**前向推理**, 而权重已经存好了 —— 所以直接加载 ckpt 算。

用法:
    python eval_e4b_from_ckpt.py <结果目录> [<结果目录> ...]
"""
import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def build_model(ckpt, prep):
    """按 checkpoint 里的元信息重建模型结构。"""
    state = ckpt['state_dict']
    arch = 'native' if any(k.startswith('branch_amp.cnn') for k in state) \
        else 'adapter'
    dual = any(k.startswith('branch_amp.') for k in state)
    with_motion = any(k.startswith('motion_head.') for k in state)
    in_dim = int(np.asarray(prep['csi_mean']).shape[0])
    diff_dim = int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]) \
        if 'prep_diff' in prep else in_dim
    if dual:
        model = T.DualBranchPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim, diff_dim=diff_dim,
            with_motion_head=with_motion, arch=arch)
    else:
        raise SystemExit('本脚本只处理双分支 checkpoint (带 motion_head 的)')
    model.load_state_dict(state, strict=True)
    return model, dict(arch=arch, dual=dual, with_motion=with_motion,
                       in_dim=in_dim, diff_dim=diff_dim)


def auroc(score, lab):
    pos, neg = score[lab], score[~lab]
    cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(cnt / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--data', default=T.DATA)
    args = ap.parse_args()

    records = T.load_records(args.data)
    _, _, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

    for d in args.dirs:
        ck_path = osp.join(d, 'best_pose_model.pth')
        if not osp.exists(ck_path):
            print("[skip] %s: 没有 best_pose_model.pth" % d)
            continue
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        prep = ck['preprocessing']
        model, info = build_model(ck, prep)
        model.eval()

        ds = T.SeqDataset(test_recs, prep, dual=info['dual'])
        ds.attach(prep)
        pred, y, mask, motion = T.predict(model, ds, dual=info['dual'],
                                         with_motion=info['with_motion'])
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])

        lab = (action != 'stand')
        ref = np.stack([ref_poses[int(s)] for s in subject])
        true_exc = np.linalg.norm(y - ref, axis=-1).mean(1)
        ap_dev = np.linalg.norm(pred - ref, axis=-1).sum(1)

        print("\n=== %s ===" % osp.basename(d))
        print("  arch=%s  feat=%s  norm=%s  ep=%s"
              % (info['arch'], prep.get('feat'), prep.get('norm'),
                 ck.get('best_epoch')))
        print("  E4  (骨架偏离幅度打分)      AUROC %.4f" % auroc(ap_dev, lab))
        if info['with_motion']:
            print("  E4b (辅助头输出打分)        AUROC %.4f"
                  % auroc(motion, lab))
            r = float(np.corrcoef(motion, true_exc)[0, 1])
            print("       与真值偏离量相关 r = %.4f" % r)
            print("       动作窗均值 %.4f  静止窗均值 %.4f"
                  % (motion[lab].mean(), motion[~lab].mean()))
            # 辅助头单独当分类器用
            thr = np.median(motion)
            acc = float(((motion > thr) == lab).mean())
            print("       中位数阈值下二分类准确率 %.4f (多数类 %.4f)"
                  % (acc, max(lab.mean(), 1 - lab.mean())))
        else:
            print("  E4b: 该 checkpoint 没有 motion_head")


if __name__ == '__main__':
    main()
