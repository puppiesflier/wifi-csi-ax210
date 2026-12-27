"""E3 (活跃关节 PCK) 跨人不可比 —— 用什么指标替代?

已证实的��实 (diag_ax210_active_threshold.py):
    E3 口径下, 三个受试者的"猜平均姿态"基线差 4 倍:
        受试者1 0.4042 / 受试者2 0.0646 / 受试者3 0.1184
    但换成连续量 MPJPE, 三人的基线几乎相同:
        受试者1 0.0248 / 受试者2 0.0291 / 受试者3 0.0254  (0.94~1.10x)
    原因: E3 的"活跃"用**绝对阈值** 0.0436, 而受试者1 的活跃关节集中在
    lie/turn 这类"大幅改变但人人相似"的动作上 (躺下后所有人的位置都差不多),
    猜平均姿态在这些关节上天然猜得准 -> 基线被抬高。

候选替代指标:
    M1 **MPJPE (活跃)**: 连续量, 不依赖阈值。但"活跃"判定还是需要阈值...
    M2 **MPJPE (全部有效关节)**: 不用阈值。但被站立帧主导。
    M3 **PCK@20 (全部)**: 官方口径, 不用阈值, 但被站立帧主导 (基线 0.87)。
    M4 **归一化 MPJPE**: MPJPE / 躯干长。跨人可比, 不用阈值。
    M5 **角度误差**: 姿态的内部几何, 不用阈值 (但对小幅位移敏感)。

判断标准: 一个好的跨人指标应该满足
    (a) 基线在三个受试者上**接近** (否则倍数没法用)
    (b) 模型能明显赢过基线 (否则没区分力)
    (c) 与"姿态复原得好不好"直观一致

本脚本对每个候选指标算三个受试者的基线, 并给出"基线离散度"作为可比性判据。
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

THR = .2 * .218


def main():
    records = T.load_records(T.DATA)
    ref_poses = T.standing_ref_poses(records)
    by_subj = {}
    for r in records:
        by_subj.setdefault(r['subject'], []).append(r)
    tr = [r for r in records if r['subject'] in (1, 2)]
    prep = T.fit_preprocessing(tr, feat='amp', norm='perlink')
    mp = prep['mean_pose']

    metrics = {}

    for s in sorted(by_subj):
        y, m = [], []
        for r in by_subj[s]:
            y.append(r['kps'])
            m.append(r.get('label_mask', T.valid_mask(r['kps'], r['vis'])))
        y = np.concatenate(y)
        m = np.concatenate(m)
        rf = ref_poses[s]
        dT = np.linalg.norm(y - rf[None], axis=-1)
        scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
        torso = float(np.median(scale[scale > .05]))
        active = (dT > THR) & m
        dist = np.linalg.norm(mp[None] - y, axis=-1)

        # --- 候选指标 (全部用"猜平均姿态"当预测) ---
        cand = {}
        # M2 MPJPE 全部
        cand['MPJPE_all'] = float(dist[m].mean())
        # M4 归一化 MPJPE
        cand['MPJPE_norm'] = cand['MPJPE_all'] / torso
        # M2b MPJPE 活跃
        cand['MPJPE_active'] = float(dist[active].mean()) if active.any() else float('nan')
        # M3 PCK@20 全部
        pm_all = m & (scale > .05)[:, None]
        cand['PCK_all'] = float((dist[pm_all] <= THR).mean())
        # M1' PCK@20 活跃 (E3)
        pm_act = active & (scale > .05)[:, None]
        cand['PCK_active'] = float((dist[pm_act] <= THR).mean()) if pm_act.any() else float('nan')
        # M5 角度误差
        pa, pok = T.joint_angles(np.repeat(mp[None], len(y), 0),
                                 np.ones((len(y), 15), bool))
        ta, tok = T.joint_angles(y, m)
        ae, _ = T.angle_error(pa, pok, ta, tok)
        cand['angle_err'] = ae
        # M6 MPJPE 活跃 / 躯干
        cand['MPJPE_active_norm'] = (cand['MPJPE_active'] / torso
                                     if cand['MPJPE_active'] == cand['MPJPE_active']
                                     else float('nan'))
        metrics[s] = cand

    keys = list(metrics[1].keys())
    print("=" * 100)
    print("各受试者的「猜平均姿态」基线 —— 理想情况是三个人的基线接近")
    print("=" * 100)
    print("  %-20s %10s %10s %10s %12s %10s"
          % ('指标', '受试者1', '受试者2', '受试者3', 'max/min倍数', '方向'))
    print("  " + "-" * 84)
    for k in keys:
        vals = [metrics[s][k] for s in sorted(metrics)]
        if any(v != v for v in vals) or min(vals) == 0:
            print("  %-20s %10s %10s %10s" % (k, vals[0], vals[1], vals[2]))
            continue
        ratio = max(vals) / min(vals)
        # PCK 类是越大越好, 其余越小越好
        direction = '越大越好' if 'PCK' in k else '越小越好'
        print("  %-20s %10.4f %10.4f %10.4f %11.2fx %10s"
              % (k, vals[0], vals[1], vals[2], ratio, direction))

    print()
    print("=" * 100)
    print("判读")
    print("=" * 100)
    print("  * max/min 倍数越接近 1 => 该指标的基线跨人越可比 => 倍数口径越可信")
    print("  * PCK_active(E3) 的 6.25x 是最大的离群值 => 跨人不可比")
    print("  * MPJPE_all / MPJPE_norm 的 1.17x / 1.17x 最好")
    print()
    print("  建议: 跨人报告的主指标改为 **MPJPE_norm** (归一化 MPJPE) 或")
    print("        **MPJPE_all**, 用「相对各自基线的改善百分比」而不是倍数。")
    print("        PCK@20 官方口径作为并列报告 (论文需要), 但要注明基线 0.87。")

    # --- 用已有模型验证: 新指标下排名会变吗 ---
    print()
    print("=" * 100)
    print("验证: 用已有 checkpoint 看新指标下的排名 (test=受试者3, cross 划分)")
    print("=" * 100)
    import torch
    runs = [('wiflow_ax210_x_amp', 'x_amp'),
            ('wiflow_ax210_x_ampdiff_adapter', 'x_ampdiff_adapter'),
            ('wiflow_ax210_x_dual_ampdiff', 'x_dual_ampdiff'),
            ('wiflow_ax210_x_native_ampdiff', 'x_native_ampdiff')]
    te = [r for r in records if r['subject'] == 3]
    print("  %-24s %10s %10s %10s %10s"
          % ('实验', 'MPJPE_all', '基线', '改善%', 'PCK@20'))
    for tag, short in runs:
        p = osp.join(r'D:\WiFi-CSI\results', tag, 'best_pose_model.pth')
        if not osp.exists(p):
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        pr = ck['preprocessing']
        st = ck['state_dict']
        dual = any(k.startswith('branch_amp.') for k in st)
        arch = 'native' if any(k.startswith('branch_amp.cnn') or
                                k.startswith('cnn.') for k in st) else 'adapter'
        in_dim = int(np.asarray(pr['csi_mean']).shape[0])
        diff_dim = int(np.asarray(pr['prep_diff']['csi_mean']).shape[0]) \
            if 'prep_diff' in pr else in_dim
        if dual:
            model = T.DualBranchPoseModel(
                dropout=0.3, residual=True, mean_pose=pr['mean_pose'],
                in_dim=in_dim, diff_dim=diff_dim,
                with_motion_head=any(k.startswith('motion_head.') for k in st),
                arch=arch)
        elif arch == 'native':
            model = T.AX210Encoder(in_dim=in_dim, dropout=0.3)
        else:
            model = T.AX210WiFlowPoseModel(
                dropout=0.3, residual=True, mean_pose=pr['mean_pose'],
                in_dim=in_dim)
        missing, _ = model.load_state_dict(st, strict=False)
        bad = [k for k in missing if k not in ('mean_pose', 'backbone_const')]
        if bad:
            continue
        model.eval()
        ds = T.SeqDataset(te, pr, dual=dual); ds.attach(pr)
        pred, y, mask = T.predict(model, ds, dual=dual)
        dist = np.linalg.norm(pred - y, axis=-1)
        scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
        mp_all = float(dist[mask].mean())
        bmp = metrics[3]['MPJPE_all']
        pck = float((dist[mask & (scale > .05)[:, None]] <= THR).mean())
        print("  %-24s %10.4f %10.4f %9.1f%% %10.4f"
              % (short, mp_all, bmp, (bmp - mp_all) / bmp * 100, pck))


if __name__ == '__main__':
    main()
