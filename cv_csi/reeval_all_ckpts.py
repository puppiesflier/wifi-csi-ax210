"""用统一口径重算所有 checkpoint 的姿态估计指标, 并回写 metrics.json。

为什么需要:
    旧实验的 metrics.json 里没有「活跃关节角误差」「动作可分性」「方差分解」
    这些新字段 (当时还没定义), 汇总表里全是 nan。而这些指标**不依赖训练**,
    只需要前向推理一次 —— 所以直接从 checkpoint 补算, 保证所有实验同口径可比。

用法:
    python reeval_all_ckpts.py [--write]      # 默认只打印, --write 回写 metrics.json
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

ROOT = r"D:\WiFi-CSI\results"


def build_model(ck):
    prep = ck['preprocessing']
    state = ck['state_dict']
    dual = any(k.startswith('branch_amp.') for k in state)
    arch = 'native' if any(k.startswith('branch_amp.cnn') or
                            k.startswith('cnn.') for k in state) else 'adapter'
    with_motion = any(k.startswith('motion_head.') for k in state)
    in_dim = int(np.asarray(prep['csi_mean']).shape[0])
    diff_dim = int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]) \
        if 'prep_diff' in prep else in_dim
    if dual:
        model = T.DualBranchPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim, diff_dim=diff_dim,
            with_motion_head=with_motion, arch=arch)
    elif arch == 'native':
        model = T.AX210Encoder(in_dim=in_dim, dropout=0.3)
    else:
        model = T.AX210WiFlowPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim)
    missing, _ = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if k not in ('mean_pose', 'backbone_const')]
    if bad:
        raise RuntimeError('缺少权重: %s' % bad[:5])
    model.eval()
    return model, prep, dict(dual=dual, arch=arch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true', help='回写 metrics.json')
    ap.add_argument('--root', default=ROOT)
    args = ap.parse_args()

    records = T.load_records(T.DATA)
    train_recs, val_recs, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

    dirs = sorted(glob.glob(osp.join(args.root, 'wiflow_ax210_*')))
    ok = 0
    for d in dirs:
        ck_path = osp.join(d, 'best_pose_model.pth')
        m_path = osp.join(d, 'metrics.json')
        if not osp.exists(ck_path):
            continue
        try:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            prep = ck['preprocessing']
            model, prep, info = build_model(ck)
            ds = T.SeqDataset(test_recs, prep, dual=info['dual'])
            ds.attach(prep)
            pred, y, mask = T.predict(model, ds, dual=info['dual'])
        except Exception as e:
            print("[skip] %s: %s" % (osp.basename(d), e))
            continue

        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
        frame = np.array([en for _, _, en in ds.samples])

        ps = T.pose_semantics_metrics(pred, y, mask, prep['mean_pose'],
                                      subject=subject, action_labels=action,
                                      src=src, frame=frame,
                                      ref_poses=ref_poses)
        ps_base = T.pose_semantics_metrics(
            np.repeat(prep['mean_pose'][None], len(y), 0), y, mask,
            prep['mean_pose'], subject=subject, action_labels=action,
            src=src, frame=frame, ref_poses=ref_poses)
        cal_ref = T.self_calib_ref(pred, subject, action)
        exc_c = T.excursion_metrics(pred, y, mask, ref_poses, subject,
                                    action_labels=action, calib_ref=cal_ref)
        sep_m, _ = T.action_separability(pred, action, src, subject)
        sep_t, _ = T.action_separability(y, action, src, subject)
        sep_b, _ = T.action_separability(
            np.repeat(prep['mean_pose'][None], len(y), 0), action, src, subject)
        vd_m = T.variance_decomposition(pred, action, subject, src)
        vd_t = T.variance_decomposition(y, action, subject, src)

        extra = dict(
            test_pose_semantics=ps,
            baseline_pose_semantics=ps_base,
            test_excursion_calib=exc_c,
            test_action_separability=sep_m,
            true_action_separability=sep_t,
            baseline_action_separability=sep_b,
            test_variance_decomposition=vd_m,
            true_variance_decomposition=vd_t,
        )
        if osp.exists(m_path):
            with open(m_path, encoding='utf-8') as f:
                m = json.load(f)
            m.update(extra)
            with open(m_path, 'w', encoding='utf-8') as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
        ok += 1
        print("%-26s E3=%.4f 角误差=%5.1f°(基线%5.1f°) 可分=%.3f "
              "(真值%.3f 基线%.3f) E4c=%.3f"
              % (osp.basename(d).replace('wiflow_ax210_', ''),
                 m.get('test_excursion', {}).get('pck20_active', 0),
                 ps.get('angle_err', float('nan')),
                 ps_base.get('angle_err', float('nan')),
                 sep_m, sep_t, sep_b, exc_c.get('auroc', float('nan'))),
              flush=True)
    print("\n处理完成: %d 个实验%s" % (ok, " (已回写 metrics.json)" if args.write else ""))


if __name__ == '__main__':
    main()
