"""检验: 哪种划分能让 val 真的预测 test?

背景: 诊断发现 legacy 划分 (train=受试1+2, val=受试1每动作1文件, test=受试3)
下 val 最优 E3 与 test E3 的相关性只有 r=0.068。

问题: 这个 r 低到底是"划分不对", 还是"跨人 E3 本身就噪声大"?

做法: 用**同一份训练好的权重** (不重训), 在不同的 val/test 组合上算 E3,
看相关性。关键洞察: 如果把 test 换成受试者2 (训练集里的人),
相关性会很高 (因为都是同一个人) —— 这就证明了"r 低是划分问题不是指标问题"。

具体:
  1. 用 native_ampdiff 的权重, 在**训练集内的受试者**上算 E3 (train 指标)
  2. 算受试者2 上的 E3 (在 legacy 划分里受试者2 是 train, 所以是 seen)
  3. 算受试者3 上的 E3 (unseen)
  对比: 同一批窗口, 换成不同受试者后 E3 变多少?

更直接的检验:
  对每个 epoch, 算 val E3 (受试者1) 与 train E3 (受试者2),
  看两者相关不相关。如果 train E3 (同一个人) 与 val E3 高度相关,
  而与 test E3 (换人) 不相关 -> 证明 E3 的**跨人方差**是主要噪声源。
"""
import csv
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        r'D:\WiFi-CSI\results\wiflow_ax210_native_ampdiff'
    records = T.load_records(T.DATA)
    tr_legacy, va_legacy, te = T.split_scheme_b(records)
    tr_cross, va_cross, _ = T.split_cross_subject(records)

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
    ref_poses = T.standing_ref_poses(records)

    def eval_on(recs, tag):
        ds = T.SeqDataset(recs, prep, dual=dual)
        ds.attach(prep)
        pred, y, mask = T.predict(model, ds, dual=dual)
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        exc = T.excursion_metrics(pred, y, mask, ref_poses, subject,
                                  action_labels=action)
        ps = T.pose_semantics_metrics(pred, y, mask, prep['mean_pose'],
                                      subject=subject, action_labels=action,
                                      ref_poses=ref_poses)
        sep, _ = T.action_separability(pred, action,
                                       np.array([ds.records[ri]['file']
                                                 for ri, _, _ in ds.samples]),
                                       subject)
        print("  %-34s E3=%.4f  角误差=%5.1f°  可分=%.3f"
              % (tag, exc.get('pck20_active', float('nan')),
                 ps.get('angle_err', float('nan')), sep))
        return exc.get('pck20_active', float('nan'))

    print("模型: %s" % osp.basename(d))
    print("\n同一个权重在不同受试者上的表现:")
    by_subj = {}
    for r in records:
        by_subj.setdefault(r['subject'], []).append(r)
    for s in sorted(by_subj):
        seen = "seen(训练过)" if s in (1, 2) else "unseen"
        eval_on(by_subj[s], "受试者%d  %s" % (s, seen))

    print("\n关键对照 —— 同一批受试者2 的窗口, 在两种划分下的角色:")
    print("  legacy 划分: 受试者2 在 train 里 (模型见过)")
    print("  cross 划分: 受试者2 是 val (模型没见过)")
    e2 = eval_on(by_subj[2], "受试者2")
    e3 = eval_on(by_subj[3], "受试者3")

    print("\n如果 E3 的跨人方差很小, 那 val/test 不相关就只能是划分问题;")
    print("反之说明 E3 本身跨人噪声就大, 换划分也救不了。")
    print("  受试者2 E3=%.4f   受试者3 E3=%.4f   差 %.4f"
          % (e2, e3, abs(e2 - e3)))


if __name__ == '__main__':
    main()
