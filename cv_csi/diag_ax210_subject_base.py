"""为什么受试者1 的基线 E3 高达 0.415, 其他人只有 0.10~0.12?

现象 (跨人划分下的基线 E3 = "猜训练集平均姿态"的活跃关节 PCK):
    受试者1  基线 0.4152   (LOSO fold0, train=受试者3)
    受试者2  基线 0.0385   (cross, train=受试者1)
    受试者3  基线 0.0957   (cross, train=受试者1)
    (legacy, train=受试1+2) 受试者1 0.4121 / 受试者2 0.0668 / 受试者3 0.1218

基线 = "用训练集的平均姿态去猜这个受试者"。基线高意味着:
    **这个受试者的站立姿态与训练集平均姿态很像**, 所以"猜平均"就猜得很准。

这直接影响跨人报告的公平性:
    在受试者1 上, 模型倍数只有 0.79 (输给基线)
    在受试者3 上, 模型倍数 4.04 (赢基线 4 倍)
    差别来自**基线本身**, 不是模型。

要查清:
    A. 各受试者的站立姿态 vs 训练集平均姿态的距离
    B. 各受试者的活跃关节真值偏离量分布 (相对各自站立参考)
       —— 如果受试者1 的动作幅度特别大, 那"猜平均"确实对他不准;
          反过来如果他动作幅度小, 猜平均就准
    C. canonical 化是否让某些受试者的姿态天然靠近平均
       (比如站位/体型导致)
    D. 结论: 跨人评估应该用什么口径? (倍数 + 每受试者的基线都要报)
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def main():
    records = T.load_records(T.DATA)
    ref_poses = T.standing_ref_poses(records)
    by_subj = {}
    for r in records:
        by_subj.setdefault(r['subject'], []).append(r)

    # ---- A. 各受试者站立姿态 与 "训练集平均姿态" 的距离 ----
    print("=" * 92)
    print("A. 各受试者的站立姿态 与 训练集平均姿态 的距离")
    print("=" * 92)
    for train_subjs, tag in (((1, 2), 'train=受试1+2'),
                             ((1,), 'train=受试1'),
                             ((2,), 'train=受试2'),
                             ((3,), 'train=受试3')):
        tr = [r for r in records if r['subject'] in train_subjs]
        prep = T.fit_preprocessing(tr, feat='amp', norm='perlink')
        mp = prep['mean_pose']
        print("  %s:" % tag)
        for s in sorted(by_subj):
            st = ref_poses[s]
            d = np.linalg.norm(mp - st, axis=-1).mean()
            # 归一到躯干长度
            torso = np.linalg.norm(st[2] - st[12], axis=-1)
            print("      受试者%d 站立姿态 到平均姿态 %.4f  (%.1f%% 躯干长)"
                  % (s, d, d / max(torso, 1e-9) * 100))

    # ---- B. 各受试者的动作幅度 ----
    print()
    print("=" * 92)
    print("B. 各受试者的「真值相对各自站立参考的偏离量」分布")
    print("=" * 92)
    print("  (这个量决定「猜平均姿态」能有多准: 偏离越大, 猜平均越不准)")
    print("  %-8s %8s %8s %8s %8s %10s"
          % ('受试者', 'p25', 'p50', 'p75', 'p90', '活跃帧占比'))
    for s in sorted(by_subj):
        devs = []
        for r in by_subj[s]:
            rf = ref_poses[s]
            d = np.linalg.norm(r['kps'] - rf[None], axis=-1).mean(1)
            devs.append(d)
        d = np.concatenate(devs)
        thr = .2 * .218
        print("  %-8d %8.4f %8.4f %8.4f %8.4f %9.1f%%"
              % (s, np.percentile(d, 25), np.percentile(d, 50),
                 np.percentile(d, 75), np.percentile(d, 90),
                 float((d > thr).mean()) * 100))

    # ---- C. 各受试者的动作幅度 vs 基线 E3 ----
    print()
    print("=" * 92)
    print("C. 关键对照: 动作幅度越小 => 猜平均姿态越准 => 基线 E3 越高")
    print("=" * 92)
    print("  %-8s %12s %12s %12s"
          % ('受试者', 'p50偏离', '活跃帧占比', '躯干长'))
    for s in sorted(by_subj):
        devs = []
        for r in by_subj[s]:
            rf = ref_poses[s]
            devs.append(np.linalg.norm(r['kps'] - rf[None], axis=-1).mean(1))
        d = np.concatenate(devs)
        thr = .2 * .218
        st = ref_poses[s]
        torso = float(np.linalg.norm(st[2] - st[12], axis=-1))
        print("  %-8d %12.4f %11.1f%% %12.4f"
              % (s, np.median(d), float((d > thr).mean()) * 100, torso))

    print()
    print("  实测基线 E3:  受试者1 0.4121 (legacy) | 受试者2 0.0668 | 受试者3 0.1218")
    print("  => 若受试者1 的动作幅度确实最小, 就完全解释了基线差异。")
    print("  => 结论: 跨人报告必须同时给出「每个受试者的基线」和「倍数」,")
    print("     单看倍数会低估受试者1 的难度, 单看绝对值会高估。")

    # ---- D. 受试者1 缺 bend, 检查动作清单 ----
    print()
    print("=" * 92)
    print("D. 各受试者的动作覆盖")
    print("=" * 92)
    for s in sorted(by_subj):
        acts = sorted(set(r['action'] for r in by_subj[s]))
        print("  受试者%d (%d 个文件): %s" % (s, len(by_subj[s]), acts))


if __name__ == '__main__':
    main()
