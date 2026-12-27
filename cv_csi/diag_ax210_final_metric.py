"""最终裁决: 到底哪个方案最好? —— 三个口径一起看

问题:
    cross 划分下, E3 口径说 x_amp 最好 (0.3866) 而 x_dual_ampdiff 第三 (0.2824);
    但 MPJPE 口径说 x_dual_ampdiff 最好 (0.0382) 而 x_amp 最差 (0.0604);
    PCK@20 口径也说 x_dual_ampdiff 最好 (0.7419)。

    而 E3 已证实**跨人不可比** (基线离散度 6.25x vs MPJPE 1.17x)。
    所以 E3 的排序不可信, 但还需要确认 MPJPE/PCK 的排序也稳。

做法:
    1. 对 cross 划分的 4 个 checkpoint, 用**多个口径**评估:
       PCK_all / MPJPE_all / MPJPE_norm / angle_err / E3 / 动作可分性 / 动态比
    2. 每个口径下算「相对各自基线的改善」, 看排序是否一致
    3. 加一个**最严格**的口径: **逐受试者 LOSO** 的三折平均
       (每个受试者都当 test, 用当轮训练的模型) —— 这是最终答案
    4. 对 LOSO 结果再算 E3 与 MPJPE 两个口径, 看是否又打架

关键判据: 一个可信的结论应该在**多个口径**下都成立。
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

THR = .2 * .218


def load_model(ck_path):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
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


def eval_all(model, prep, recs, dual, ref_poses):
    ds = T.SeqDataset(recs, prep, dual=dual)
    ds.attach(prep)
    pred, y, mask = T.predict(model, ds, dual=dual)
    action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])

    # 基线 (猜训练集平均姿态)
    mp = prep['mean_pose']
    dist_b = np.linalg.norm(mp[None] - y, axis=-1)
    dist_p = np.linalg.norm(pred - y, axis=-1)
    scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    ok = mask & (scale > .05)[:, None]

    ref_true = np.stack([ref_poses[int(s)] for s in subject])
    dT = np.linalg.norm(y - ref_true, axis=-1)
    active = (dT > THR) & mask
    act_ok = active & (scale > .05)[:, None]

    torso = float(np.median(scale[scale > .05]))
    out = {}
    out['PCK_all'] = float((dist_p[ok] <= THR).mean())
    out['PCK_all_base'] = float((dist_b[ok] <= THR).mean())
    out['MPJPE_all'] = float(dist_p[mask].mean())
    out['MPJPE_all_base'] = float(dist_b[mask].mean())
    out['MPJPE_norm'] = out['MPJPE_all'] / torso
    out['MPJPE_norm_base'] = out['MPJPE_all_base'] / torso
    out['E3'] = float((dist_p[act_ok] <= THR).mean()) if act_ok.any() else float('nan')
    out['E3_base'] = float((dist_b[act_ok] <= THR).mean()) if act_ok.any() else float('nan')
    pa, pok = T.joint_angles(pred, mask)
    ta, tok = T.joint_angles(y, mask)
    out['angle_err'], _ = T.angle_error(pa, pok, ta, tok)
    ba, bok = T.joint_angles(np.repeat(mp[None], len(y), 0), np.ones((len(y), 15), bool))
    out['angle_err_base'], _ = T.angle_error(ba, bok, ta, tok)
    out['sep'], _ = T.action_separability(pred, action, src, subject)
    out['exc'] = T.excursion_metrics(pred, y, mask, ref_poses, subject,
                                    action_labels=action)
    return out


def report(rows, title):
    print()
    print("=" * 116)
    print(title)
    print("=" * 116)
    print("  %-24s %9s %9s %9s %9s %9s %9s %8s"
          % ('实验', 'PCK_all', 'MPJPE', 'MPJPE基线', 'MPJPE改善', '角误差', '角基线', '可分'))
    print("  " + "-" * 104)
    for tag, m in rows:
        pck_imp = (m['PCK_all'] - m['PCK_all_base']) / m['PCK_all_base'] * 100
        mp_imp = (m['MPJPE_all_base'] - m['MPJPE_all']) / m['MPJPE_all_base'] * 100
        print("  %-24s %9.4f %9.4f %9.4f %8.1f%% %9.1f %9.1f %8.3f"
              % (tag, m['PCK_all'], m['MPJPE_all'], m['MPJPE_all_base'],
                 mp_imp, m['angle_err'], m['angle_err_base'], m['sep']))
    # 各口径的排序
    print()
    print("  各口径排序 (从好到差):")
    for key, rev, name in (
            ('PCK_all', True, 'PCK_all ↑'),
            ('MPJPE_all', False, 'MPJPE ↓'),
            ('E3', True, 'E3 ↑'),
            ('angle_err', False, '角误差 ↓'),
            ('sep', True, '动作可分 ↑')):
        vals = [(tag, m[key]) for tag, m in rows if m[key] == m[key]]
        if not vals:
            continue
        s = sorted(vals, key=lambda x: -x[1] if rev else x[1])
        print("    %-14s %s" % (name, ' > '.join('%s' % t for t, _ in s)))


def main():
    records = T.load_records(T.DATA)
    ref_poses = T.standing_ref_poses(records)
    _, _, te = T.split_cross_subject(records)

    # ---- cross 划分的 4 个配置 ----
    print("=" * 116)
    print("A. cross 划分 (train=受试1, val=受试2, test=受试3) —— 四个口径的排序")
    print("=" * 116)
    cross = [('x_amp', 'amp 单分支'),
             ('x_ampdiff_adapter', 'ampdiff 单分支'),
             ('x_dual_ampdiff', '双分支+辅助头'),
             ('x_native_ampdiff', 'native 单分支')]
    rows = []
    for tag, desc in cross:
        p = osp.join(r'D:\WiFi-CSI\results', 'wiflow_ax210_' + tag,
                     'best_pose_model.pth')
        if not osp.exists(p):
            continue
        model, prep, info = load_model(p)
        rows.append((desc, eval_all(model, prep, te, info['dual'], ref_poses)))
    report(rows, "cross 划分结果 (test = 受试者3)")

    # ---- LOSO 三折 (若已跑完) ----
    import glob
    loso = sorted(glob.glob(r'D:\WiFi-CSI\results\wiflow_ax210_loso_*_f*'))
    by_cfg = {}
    for d in loso:
        import re
        m = re.match(r'wiflow_ax210_loso_(.+)_f(\d+)$', osp.basename(d))
        if not m:
            continue
        cfg, fold = m.group(1), int(m.group(2))
        by_cfg.setdefault(cfg, {})[fold] = d
    if by_cfg:
        print()
        print("=" * 116)
        print("B. LOSO 三折 (每个受试者都当过 test) —— 按折聚合")
        print("=" * 116)
        for cfg, folds in sorted(by_cfg.items()):
            if len(folds) < 1:
                continue
            rows = []
            for fold in sorted(folds):
                p = osp.join(folds[fold], 'best_pose_model.pth')
                if not osp.exists(p):
                    continue
                model, prep, info = load_model(p)
                # 该折的 test 受试者
                tr2, va2, te2 = T.split_cross_subject_losubject(records, fold=fold)
                m = eval_all(model, prep, te2, info['dual'], ref_poses)
                rows.append(('f%d(test=受试%d)' % (fold, te2[0]['subject']), m))
            if rows:
                report(rows, "配置: %s  (%d 折)" % (cfg, len(rows)))


if __name__ == '__main__':
    main()
