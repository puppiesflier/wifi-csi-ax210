"""检验: 跨人评估的分数下降, 是"泛化失败"还是"训练数据变少"?

现象:
    legacy (train=受试1+2, val=受试1seen)   test E3 = 0.3427  基线 0.122  2.81x
    cross  (train=受试1,    val=受试2unseen)  test E3 = 0.2096  基线 0.0957 2.19x
两种划分的 test 都是受试者3, 唯一区别是训练时有没有受试者2。

两种解释:
    H1 跨人泛化失败: 加上受试者2 让模型更能泛化到受试者3
    H2 训练数据量效应: 纯粹因为多了一个人的数据 (1100 -> 1787 窗口),
       与"泛化"无关

判别方法: 做 2x2 实验
    (train=1, test=3)   单人训练, 跨人
    (train=1+2, test=3) 双人训练, 跨人
    (train=1+2, test=2) 双人训练, 但 test 是**见过的**受试者2  -> 同人
    (train=1,   test=1) 单人训练, test 是**见过的**受试者1  -> 同人
如果 "双人+跨人" 明显好于 "单人+同人", 那是 H1 (泛化);
如果 "双人+同人" 明显好于 "单人+同人", 那主要是 H2 (数据量)。

用**同一个权重**在受试者2 上评估即可拿到 "双人+同人" 这一格
(因为 legacy 训练时受试者2 在 train 里)。
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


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
    else:
        model = T.AX210Encoder(in_dim=in_dim, dropout=0.3) if arch == 'native' \
            else T.AX210WiFlowPoseModel(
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
    by_subj = {}
    for r in records:
        by_subj.setdefault(r['subject'], []).append(r)

    runs = [
        ('legacy 双人训练(train=1+2)', r'D:\WiFi-CSI\results\wiflow_ax210_native_ampdiff'),
        ('cross  单人训练(train=1)', r'D:\WiFi-CSI\results\wiflow_ax210_x_native_ampdiff'),
    ]

    print("=" * 96)
    print("2x2: 训练人数 x 测试是否见过 (E3 活跃关节 PCK / 倍数)")
    print("=" * 96)
    table = {}
    for tag, d in runs:
        if not osp.exists(osp.join(d, 'best_pose_model.pth')):
            print("[skip] %s" % tag)
            continue
        model, prep, info = load_model(d)
        row = {}
        for s in sorted(by_subj):
            ds = T.SeqDataset(by_subj[s], prep, dual=info['dual'])
            ds.attach(prep)
            pred, y, mask = T.predict(model, ds, dual=info['dual'])
            action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
            subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
            exc = T.excursion_metrics(pred, y, mask, ref_poses, subject,
                                      action_labels=action)
            base = T.excursion_metrics(
                np.repeat(prep['mean_pose'][None], len(y), 0), y, mask,
                ref_poses, subject, action_labels=action)
            e3 = exc.get('pck20_active', float('nan'))
            b3 = base.get('pck20_active', float('nan'))
            row[s] = (e3, b3)
            seen = 'seen ' if (tag.startswith('legacy') and s in (1, 2)) or \
                (tag.startswith('cross') and s == 1) else 'unseen'
            print("  %-30s 受试者%d (%s): E3=%.4f  基线=%.4f  倍数=%.2f"
                  % (tag, s, seen, e3, b3, e3 / max(b3, 1e-9)))
        table[tag] = row

    print()
    print("=" * 96)
    print("判读")
    print("=" * 96)
    leg = table.get('legacy 双人训练(train=1+2)', {})
    cro = table.get('cross  单人训练(train=1)', {})
    if leg and cro:
        # 双人+跨人 (受试者3) vs 单人+跨人 (受试者3)
        print("  双人训练 -> 受试者3(未见): E3=%.4f (%.2fx)"
              % (leg[3][0], leg[3][0] / max(leg[3][1], 1e-9)))
        print("  单人训练 -> 受试者3(未见): E3=%.4f (%.2fx)"
              % (cro[3][0], cro[3][0] / max(cro[3][1], 1e-9)))
        print("  双人训练 -> 受试者2(已见): E3=%.4f (%.2fx)"
              % (leg[2][0], leg[2][0] / max(leg[2][1], 1e-9)))
        print("  单人训练 -> 受试者1(已见): E3=%.4f (%.2fx)"
              % (cro[1][0], cro[1][0] / max(cro[1][1], 1e-9)))
        print()
        gain_unseen = leg[3][0] / max(cro[3][0], 1e-9)
        gain_seen = leg[2][0] / max(cro[1][0], 1e-9)
        print("  加一个人的数据, 跨人提升 %.2fx ; 同人提升 %.2fx" % (gain_unseen, gain_seen))
        if gain_unseen > gain_seen * 1.15:
            print("  -> 跨人提升更大 => **H1 泛化**: 多一个人的数据确实提升了泛化能力")
        elif gain_seen > gain_unseen * 1.15:
            print("  -> 同人提升更大 => **H2 数据量**: 主要是训练样本变多, 与泛化无关")
        else:
            print("  -> 两者接近 => 主要是**数据量效应**, 不是泛化能力差异")


if __name__ == '__main__':
    main()
