"""E3 的「活跃」判定用绝对阈值 0.0436, 这对不同受试者不公平。

现象:
    受试者1  基线 E3 = 0.4121 (legacy)   <- 最高
    受试者3  基线 E3 = 0.1218
    受试者2  基线 E3 = 0.0668            <- 最低

而各受试者的动作幅度:
    受试者1  p50 偏离 0.0193   活跃帧占比 16.9%   (动作幅度最小)
    受试者2  p50 偏离 0.0083   活跃帧占比 24.8%
    受试者3  p50 偏离 0.0120   活跃帧占比 19.1%

假设: 阈值 0.0436 是**绝对**的 (0.2 × 0.218 躯干长), 但每个人动作幅度不同。
    受试者1 的大动作帧绝对偏离也小, 于是"活跃关节"判定得太少,
    只剩下少数几个判得准的关节 -> 基线 E3 被抬高。
    → 基线 E3 高 = "活跃关节太少, 样本太少, 方差大", 不是"这个人容易猜"

检验:
    A. 改成**相对阈值** (偏离 > k × 该受试者自己的 p75 偏离):
       如果受试者1 的基线 E3 掉下来, 假设成立
    B. 各受试者"活跃关节数"的绝对值对比
    C. 换成 MPJPE_active (连续量, 不依赖阈值) 后, 基线是否还差 4 倍?
       —— 如果不差了, 说明差异纯粹来自阈值口径

如果 C 显示 MPJPE 口径下三个受试者的基线接近, 那 E3 的巨大差异就是
**度量口径造成的假象**, 跨人报告应该改用 MPJPE 或相对阈值口径。
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

THR_ABS = .2 * .218


def main():
    records = T.load_records(T.DATA)
    ref_poses = T.standing_ref_poses(records)
    by_subj = {}
    for r in records:
        by_subj.setdefault(r['subject'], []).append(r)

    # 用 legacy 的 train (受试1+2) 算平均姿态
    tr = [r for r in records if r['subject'] in (1, 2)]
    prep = T.fit_preprocessing(tr, feat='amp', norm='perlink')
    mp = prep['mean_pose']

    print("=" * 100)
    print("A. 各受试者: 活跃关节数 与 基线 E3 (绝对阈值口径)")
    print("=" * 100)
    print("  %-8s %12s %12s %12s %12s"
          % ('受试者', '活跃关节数', '有效关节数', '活跃占比', '基线E3'))
    for s in sorted(by_subj):
        y, m = [], []
        for r in by_subj[s]:
            y.append(r['kps'])
            m.append(r.get('label_mask', T.valid_mask(r['kps'], r['vis'])))
        y = np.concatenate(y)
        m = np.concatenate(m)
        rf = ref_poses[s]
        dT = np.linalg.norm(y - rf[None], axis=-1)
        active = (dT > THR_ABS) & m
        # 基线: 猜平均姿态, 在活跃关节上的 PCK
        dist = np.linalg.norm(mp[None] - y, axis=-1)
        scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
        pck_mask = active & (scale > .05)[:, None]
        e3 = float((dist[pck_mask] <= THR_ABS).mean()) if pck_mask.sum() else float('nan')
        print("  %-8d %12d %12d %11.1f%% %12.4f"
              % (s, int(active.sum()), int(m.sum()),
                 float(active.sum()) / max(int(m.sum()), 1) * 100, e3))

    print()
    print("=" * 100)
    print("B. 换成连续量 MPJPE_active (不依赖阈值) 后, 基线还差 4 倍吗?")
    print("=" * 100)
    print("  %-8s %14s %14s %14s"
          % ('受试者', 'MPJPE_active', 'MPJPE_all', 'MPJPE相对基线'))
    base_all = []
    vals = {}
    for s in sorted(by_subj):
        y, m = [], []
        for r in by_subj[s]:
            y.append(r['kps'])
            m.append(r.get('label_mask', T.valid_mask(r['kps'], r['vis'])))
        y = np.concatenate(y)
        m = np.concatenate(m)
        rf = ref_poses[s]
        dT = np.linalg.norm(y - rf[None], axis=-1)
        active = (dT > THR_ABS) & m
        dist = np.linalg.norm(mp[None] - y, axis=-1)
        mp_act = float(dist[active].mean()) if active.sum() else float('nan')
        mp_all = float(dist[m].mean())
        vals[s] = (mp_act, mp_all)
        base_all.append(mp_all)
    mean_base = float(np.mean(base_all))
    for s in sorted(vals):
        print("  %-8d %14.4f %14.4f %13.2fx"
              % (s, vals[s][0], vals[s][1], vals[s][1] / mean_base))

    print()
    print("  -> 若 MPJPE_all 的倍数接近, 而 E3 的倍数差 4 倍,")
    print("     说明 E3 的巨大差异**主要来自阈值口径**(活跃关节太少)。")

    print()
    print("=" * 100)
    print("C. 相对阈值口径: 偏离 > k × 该受试者自己的 p75")
    print("=" * 100)
    print("  %-8s %12s %12s %12s %12s"
          % ('受试者', 'p75偏离', 'k=1.0基线E3', 'k=1.5基线E3', 'k=2.0基线E3'))
    for s in sorted(by_subj):
        y, m = [], []
        for r in by_subj[s]:
            y.append(r['kps'])
            m.append(r.get('label_mask', T.valid_mask(r['kps'], r['vis'])))
        y = np.concatenate(y)
        m = np.concatenate(m)
        rf = ref_poses[s]
        dT = np.linalg.norm(y - rf[None], axis=-1)
        p75 = float(np.percentile(dT[m], 75))
        dist = np.linalg.norm(mp[None] - y, axis=-1)
        row = []
        for k in (1.0, 1.5, 2.0):
            act = (dT > k * p75) & m
            pm = act & (np.linalg.norm(y[:, 2] - y[:, 12], axis=-1) > .05)[:, None]
            row.append(float((dist[pm] <= THR_ABS).mean()) if pm.sum() else float('nan'))
        print("  %-8d %12.4f %12.4f %12.4f %12.4f"
              % (s, p75, row[0], row[1], row[2]))

    print()
    print("=" * 100)
    print("D. 逐动作看: 受试者1 的活跃关节集中在哪?")
    print("=" * 100)
    print("  %-22s %10s %10s %10s"
          % ('动作', '受试者1', '受试者2', '受试者3'))
    acts = sorted(set(r['action'] for r in records))
    for a in acts:
        row = []
        for s in sorted(by_subj):
            rs = [r for r in by_subj[s] if r['action'] == a]
            if not rs:
                row.append('-')
                continue
            y = np.concatenate([r['kps'] for r in rs])
            m = np.concatenate([r.get('label_mask',
                                       T.valid_mask(r['kps'], r['vis']))
                                for r in rs])
            dT = np.linalg.norm(y - ref_poses[s][None], axis=-1)
            act = (dT > THR_ABS) & m
            row.append('%5.1f%%' % (float(act.sum()) / max(int(m.sum()), 1) * 100))
        print("  %-22s %10s %10s %10s" % (a, row[0], row[1], row[2]))


if __name__ == '__main__':
    main()
