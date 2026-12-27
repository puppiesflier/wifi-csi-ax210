"""诊断: E4/E4b 反向 (AUROC < 0.5) 的根因是不是"跨人参考姿态偏差"。

现象 (实测):
    dual_motion_combo  E4 AUROC 0.137,  E4b AUROC 0.244  (都 < 0.5)
    辅助头: 动作窗均值 0.039  <  静止窗均值 0.0555

假设 H: 模型对受试者3 的输出带一个**系统偏置** (常数偏移)。
    静止帧: |pred - ref| ≈ |偏置| (大, 因为模型把静止帧也推歪了)
    动作帧: 模型向 mean_pose 收缩 (E1 幅度比只有 0.48),
            而 mean_pose 与 ref 的距离小于偏置, 所以 |pred - ref| 反而小
    => 打分"动作 < 静止", AUROC < 0.5

如果 H 成立, 有一个**部署时合法**的修法:
    用模型自己在该受试者静止时的输出做参考 (自校准),
    而不是用真值算的 standing_ref_poses。
    真实部署时本来就要先让受试者站定几秒做基线。

本脚本对比三种参考:
    A. 真值 standing_ref_poses (当前口径)
    B. 模型在受试者 stand 文件上的平均输出 (自校准, 部署可行)
    C. 模型在**所有**测试窗口上的中位数输出 (完全无监督)
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def auroc(score, lab):
    pos, neg = score[lab], score[~lab]
    cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(cnt / (len(pos) * len(neg)))


def main():
    runs = sys.argv[1:]
    records = T.load_records(T.DATA)
    _, _, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

    for d in runs:
        ck_path = osp.join(d, 'best_pose_model.pth')
        if not osp.exists(ck_path):
            print("[skip] %s" % d)
            continue
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        prep = ck['preprocessing']
        state = ck['state_dict']
        arch = 'native' if any(k.startswith('branch_amp.cnn') for k in state) \
            else 'adapter'
        dual = any(k.startswith('branch_amp.') for k in state)
        in_dim = int(np.asarray(prep['csi_mean']).shape[0])
        diff_dim = int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]) \
            if 'prep_diff' in prep else in_dim
        model = T.DualBranchPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim, diff_dim=diff_dim,
            with_motion_head=any(k.startswith('motion_head.') for k in state),
            arch=arch)
        model.load_state_dict(state, strict=True)
        model.eval()

        ds = T.SeqDataset(test_recs, prep, dual=dual)
        ds.attach(prep)
        pred, y, mask, motion = T.predict(model, ds, dual=dual,
                                         with_motion=True)
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
        lab = (action != 'stand')

        print("\n=== %s ===" % osp.basename(d))
        print("  每动作的平均 |pred - 真值站立参考| (模型输出偏置的直接证据):")
        for a in sorted(set(action)):
            sel = (action == a)
            ref = np.stack([ref_poses[int(s)] for s in subject[sel]])
            dev = np.linalg.norm(pred[sel] - ref, axis=-1).mean(1)
            true_dev = np.linalg.norm(y[sel] - ref, axis=-1).mean(1)
            print("    %-22s |pred-ref|=%.4f   |true-ref|=%.4f   比值 %.2f"
                  % (a, dev.mean(), true_dev.mean(),
                     dev.mean() / max(true_dev.mean(), 1e-9)))

        # --- 三种参考 ---
        refs = {}
        # A. 真值站立参考
        refs['A 真值站立参考'] = np.stack([ref_poses[int(s)] for s in subject])
        # B. 模型在该受试者 stand 文件上的平均输出 (自校准)
        cal = {}
        for s in sorted(set(subject)):
            sel = (subject == s) & (action == 'stand')
            if sel.sum() == 0:
                continue
            cal[int(s)] = pred[sel].mean(0)
        refs['B 模型自校准(stand均值)'] = np.stack(
            [cal[int(s)] if int(s) in cal else refs['A 真值站立参考'][i]
             for i, s in enumerate(subject)])
        # C. 模型在所有测试窗口上的中位数输出 (完全无监督)
        med = np.median(pred, axis=0)
        refs['C 模型全局中位数'] = np.repeat(med[None], len(pred), 0)

        print("  动静 AUROC (三种参考):")
        for name, rf in refs.items():
            dP = np.linalg.norm(pred - rf, axis=-1)
            s_sum = dP.sum(1)
            s_mean = dP.mean(1)
            print("    %-22s  求和打分 %.4f   均值打分 %.4f"
                  % (name, auroc(s_sum, lab), auroc(s_mean, lab)))

        # 顺带看: 用模型自校准后的参考, 重新算 E1/E3
        rf = refs['B 模型自校准(stand均值)']
        dP = np.linalg.norm(pred - rf, axis=-1)
        dT = np.linalg.norm(y - ref_poses[int(subject[0])][None]
                            if False else y - refs['A 真值站立参考'], axis=-1)
        thr = .2 * .218
        active = (dT > thr) & mask
        if active.sum():
            print("    自校准参考下: E1 幅度比 %.4f   E3 活跃关节 PCK %.4f"
                  % (dP[active].mean() / max(dT[active].mean(), 1e-12),
                     float((np.linalg.norm(pred - y, axis=-1)[active] <= thr).mean())))
        if motion is not None:
            print("    辅助头: AUROC %.4f (与真值偏离量 r=%.4f)"
                  % (auroc(motion, lab),
                     float(np.corrcoef(motion, dT.mean(1))[0, 1])))


if __name__ == '__main__':
    main()
