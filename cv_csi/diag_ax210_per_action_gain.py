"""逐动作看: 模型到底在哪些动作上真的进步了?

现象 (cross 划分, test=受试者3):
    x_dual_ampdiff 逐动作 PCK@20 (模型 / 常数基线):
        lie            0.4097 / 0.3430   <- 模型赢 20%
        bend           0.8736 / 0.8751   <- 基本打平
        sit            0.6176 / 0.9203   <- 模型输
        其他            模型都输, 但基线高达 0.87~0.94

关键洞察:
    「猜平均站姿」这个基线在小动作上本来就几乎全对 (0.87~0.94),
    所以模型即使有真实进步, 也会因为基线太高而显示为"输"。
    **逐动作的 PCK 差值被基线强度掩盖了。**

要算的:
    1. 逐动作的「相对基线的改善百分比」
    2. 一个更公平的对照: **按动作类别分组**, 看模型在"大幅改变姿态"的动作上
       (bend/lie/sit/squat) vs "小幅动作" (lift/turn/walk) 上的差异
       —— 假设: 模型的优势在大幅动作上, 因为那里的基线低、信息量大
    3. 关节角误差的逐动作对比 (连续量, 不受基线天花板影响)
    4. MPJPE 的逐动作对比

用法: python diag_ax210_per_action_gain.py
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

THR = .2 * .218

# 大幅改变姿态 vs 小幅动作
BIG = {'bend', 'lie', 'sit', 'squat'}
SMALL = {'both_lift', 'left_lift', 'right_lift', 'left_turn', 'right_turn',
         'front_walk', 'left_and_right_walk', 'stand'}


def load_model(d):
    ck = torch.load(osp.join(d, 'best_pose_model.pth'), map_location='cpu',
                    weights_only=False)
    prep = ck['preprocessing']
    state = ck['state_dict']
    dual = any(k.startswith('branch_amp.') for k in state)
    arch = 'native' if any(k.startswith('branch_amp.cnn') or
                            k.startswith('cnn.') for k in state) else 'adapter'
    in_dim = int(np.asarray(prep['csi_mean']).shape[0])
    diff_dim = int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]) \
        if 'prep_diff' in prep else in_dim
    if dual:
        model = T.DualBranchPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim, diff_dim=diff_dim,
            with_motion_head=any(k.startswith('motion_head.') for k in state),
            arch=arch)
    elif arch == 'native':
        model = T.AX210Encoder(in_dim=in_dim, dropout=0.3)
    else:
        model = T.AX210WiFlowPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim)
    missing, _ = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if k not in ('mean_pose', 'backbone_const')]
    if bad:
        raise RuntimeError(bad[:5])
    model.eval()
    return model, prep, dict(dual=dual)


def main():
    records = T.load_records(T.DATA)
    ref_poses = T.standing_ref_poses(records)
    _, _, te = T.split_cross_subject(records)

    runs = [('wiflow_ax210_x_dual_ampdiff', '双分支+辅助头'),
            ('wiflow_ax210_x_ampdiff_adapter', 'ampdiff 单分支'),
            ('wiflow_ax210_x_amp', '纯 amp 单分支')]

    for tag, desc in runs:
        d = osp.join(r'D:\WiFi-CSI\results', tag)
        if not osp.exists(osp.join(d, 'best_pose_model.pth')):
            continue
        model, prep, info = load_model(d)
        ds = T.SeqDataset(te, prep, dual=info['dual'])
        ds.attach(prep)
        pred, y, mask = T.predict(model, ds, dual=info['dual'])
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        mp = prep['mean_pose']

        print()
        print("=" * 104)
        print("%s  (cross 划分, test=受试者3)" % desc)
        print("=" * 104)
        print("  %-22s %8s %8s %9s %9s %9s %9s"
              % ('动作', 'PCK模型', 'PCK基线', '改善%', 'MPJPE模型', 'MPJPE基线', '改善%'))
        print("  " + "-" * 92)
        agg = {'big': [], 'small': []}
        for a in sorted(set(action.tolist())):
            sel = action == a
            dp = np.linalg.norm(pred[sel] - y[sel], axis=-1)
            db = np.linalg.norm(mp[None] - y[sel], axis=-1)
            sc = np.linalg.norm(y[sel][:, 2] - y[sel][:, 12], axis=-1)
            ok = mask[sel] & (sc > .05)[:, None]
            pck_p = float((dp[ok] <= THR).mean())
            pck_b = float((db[ok] <= THR).mean())
            mp_p = float(dp[mask[sel]].mean())
            mp_b = float(db[mask[sel]].mean())
            imp_p = (pck_p - pck_b) / max(pck_b, 1e-9) * 100
            imp_m = (mp_b - mp_p) / max(mp_b, 1e-9) * 100
            print("  %-22s %8.4f %8.4f %8.1f%% %9.4f %9.4f %8.1f%%"
                  % (a, pck_p, pck_b, imp_p, mp_p, mp_b, imp_m))
            key = 'big' if a in BIG else 'small'
            agg[key].append((imp_p, imp_m, pck_b))

        print()
        for key, name in (('big', '大幅改变姿态 (bend/lie/sit/squat)'),
                          ('small', '小幅动作 (lift/turn/walk/stand)')):
            if not agg[key]:
                continue
            v = agg[key]
            print("  %-34s 平均: PCK改善 %6.1f%%   MPJPE改善 %6.1f%%   "
                  "基线PCK %.3f"
                  % (name, np.mean([x[0] for x in v]),
                     np.mean([x[1] for x in v]),
                     np.mean([x[2] for x in v])))


if __name__ == '__main__':
    main()
