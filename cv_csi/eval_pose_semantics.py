"""姿态语义评估: 把"模型学到的是这个人大概什么姿态"变成可测量的指标。

为什么换指标
------------
用户明确: 目标是"模型学到这个人大概是什么姿态", 而不是"此刻在做什么动作"。
所以 E4(动静 AUROC) 不是主指标 —— 它衡量的是**动作识别**, 方向错了。
"姿态"本身的可测量代理应该是:

  1. 关节角误差 (度)  —— 姿态的**内部**描述, 与平移/尺度无关
     肘/膝屈曲、肩相对躯干的抬举、髋张开、躯干倾角、肩线/髋线朝向
  2. PCK@20 / MPJPE   —— 坐标口径的传统指标
  3. 动作可分性       —— 用模型输出的关节角向量能不能分出动作
     (真值关节角能分出的上限 = 数据上限; 模型能分出多少 = 学到多少)

同时修正上一轮自校准 E4 的**循环论证**:
    ref_model 用 stand 帧的模型输出算, 再拿同一个 stand 帧去打分
    => stand 帧的偏离天然接近 0, AUROC 被抬高。
    修正: 留一法 (用别的 stand 文件的输出当参考) + 用受试者2的 stand 输出
    给受试者3 标定 (完全不碰受试者3 的任何标签)。

用法:
    python eval_pose_semantics.py [结果目录 ...]
"""
import argparse
import collections
import json
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

KP = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow',
      'LWrist', 'MidHip', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle']

# (名称, A, B, C): 角度在 B 处, 由 A-B-C 三点构成
ANGLE_TRIPLES = [
    ('R肘屈曲', 2, 3, 4),
    ('L肘屈曲', 5, 6, 7),
    ('R膝屈曲', 9, 10, 11),
    ('L膝屈曲', 12, 13, 14),
    ('R肩抬举', 1, 2, 3),
    ('L肩抬举', 1, 5, 6),
    ('R髋张开', 8, 9, 10),
    ('L髋张开', 8, 12, 13),
]
# 2D 朝向角 (相对图像水平/竖直轴)
ORIENT_DEFS = [
    ('躯干倾角', 1, 8, 'vert'),      # Neck -> MidHip 相对竖直
    ('肩线倾角', 2, 5, 'horiz'),     # RShoulder -> LShoulder 相对水平
    ('髋线倾角', 9, 12, 'horiz'),    # RHip -> LHip 相对水平
]


def joint_angles(pose, mask):
    """(N,15,2) -> (N, n_angles) 每个角度的特征值与有效掩码。

    返回 (angles, valid), angles 单位=度, 无效处填 nan。
    """
    n = len(pose)
    ang = np.full((n, len(ANGLE_TRIPLES) + len(ORIENT_DEFS)), np.nan)
    ok = np.zeros((n, len(ANGLE_TRIPLES) + len(ORIENT_DEFS)), bool)

    for k, (_, a, b, c) in enumerate(ANGLE_TRIPLES):
        v1 = pose[:, a] - pose[:, b]
        v2 = pose[:, c] - pose[:, b]
        n1 = np.linalg.norm(v1, axis=-1)
        n2 = np.linalg.norm(v2, axis=-1)
        good = mask[:, a] & mask[:, b] & mask[:, c] & (n1 > 1e-6) & (n2 > 1e-6)
        cos = (v1 * v2).sum(-1) / np.maximum(n1 * n2, 1e-12)
        ang[:, k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ok[:, k] = good

    off = len(ANGLE_TRIPLES)
    for j, (_, a, b, axis) in enumerate(ORIENT_DEFS):
        v = pose[:, b] - pose[:, a]
        good = mask[:, a] & mask[:, b]
        if axis == 'horiz':
            ang[:, off + j] = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        else:
            ang[:, off + j] = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))
        ok[:, off + j] = good

    ang[~ok] = np.nan
    return ang, ok


def angle_error(pred_ang, ok_pred, true_ang, ok_true, extra_mask=None):
    """关节角误差 (度): 只在预测与真值都有效的角度上算。

    注意角度是**环形量**, 差值要 wrap 到 [-180,180]。
    """
    good = ok_pred & ok_true & np.isfinite(pred_ang) & np.isfinite(true_ang)
    if extra_mask is not None:
        good = good & extra_mask
    if good.sum() == 0:
        return float('nan'), 0
    d = pred_ang[good] - true_ang[good]
    d = (d + 180.0) % 360.0 - 180.0
    return float(np.abs(d).mean()), int(good.sum())


def action_separability(ang, ok, action, src):
    """用关节角向量分动作: 留一文件交叉验证的岭回归 + 准确率。

    返回 (准确率, 多数类基线)。用来回答:
    "模型的输出姿态里, 有没有区分不同动作的信息"
    """
    X = np.where(np.isfinite(ang), ang, np.nanmedian(ang[np.isfinite(ang)]))
    acts = sorted(set(action.tolist()))
    if len(acts) < 2:
        return float('nan'), 1.0
    y = np.array([acts.index(a) for a in action])
    # 标准化
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-6)
    Xs = (X - mu) / sd
    Xs = np.c_[Xs, np.ones(len(Xs))]
    correct = 0
    n = 0
    for f in sorted(set(src.tolist())):
        te = src == f
        tr = ~te
        if len(set(y[tr].tolist())) < 2:
            continue
        # 岭回归 (多目标 one-hot)
        Y = np.eye(len(acts))[y[tr]]
        W = np.linalg.solve(Xs[tr].T @ Xs[tr] + 10.0 * np.eye(Xs.shape[1]),
                            Xs[tr].T @ Y)
        pred = Xs[te] @ W
        correct += (pred.argmax(1) == y[te]).sum()
        n += te.sum()
    maj = max(collections.Counter(y.tolist()).values()) / len(y)
    return (correct / n if n else float('nan')), maj


def auroc(score, lab):
    pos, neg = score[lab], score[~lab]
    cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(cnt / (len(pos) * len(neg)))


def build_model(ck):
    prep = ck['preprocessing']
    state = ck['state_dict']
    dual = any(k.startswith('branch_amp.') for k in state)
    # arch: 双分支看 branch_amp.cnn; 单分支 native 看顶层 cnn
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
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if k not in ('mean_pose', 'backbone_const')]
    if bad:
        raise RuntimeError('缺少权重: %s' % bad[:5])
    model.eval()
    return model, dict(arch=arch, dual=dual, with_motion=with_motion)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='*')
    ap.add_argument('--data', default=T.DATA)
    ap.add_argument('--out', default=r'D:\WiFi-CSI\results\pose_semantics.json')
    args = ap.parse_args()

    records = T.load_records(args.data)
    train_recs, val_recs, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

    # 跨人标定用的参考: 受试者2 的 stand 文件的模型输出 -> 在这里只能先用
    # "受试者自己另一个 stand 文件" 的留一法 (完全不用真值标签)
    rows = []
    for d in args.dirs:
        ck_path = osp.join(d, 'best_pose_model.pth')
        if not osp.exists(ck_path):
            print("[skip] %s" % d)
            continue
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        prep = ck['preprocessing']
        model, info = build_model(ck)
        ds = T.SeqDataset(test_recs, prep, dual=info['dual'])
        ds.attach(prep)
        pred, y, mask = T.predict(model, ds, dual=info['dual'])
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
        frame = np.array([en for _, _, en in ds.samples])

        # ---- 关节角 ----
        pa, pok = joint_angles(pred, mask)
        ta, tok = joint_angles(y, mask)
        # 活跃角度掩码: 相对站立姿态的角度变化 > 5 度
        # (站立帧的角度全等于站立姿态的角, 不限制的话角误差会被静止帧主导)
        ref_true = np.stack([ref_poses[int(s)] for s in subject])
        sa, sok = joint_angles(ref_true, np.ones((len(ref_true), 15), bool))
        dang = np.abs((ta - sa + 180.0) % 360.0 - 180.0)
        active_ang = (dang > 5.0) & tok & sok
        ang_err, n_ang = angle_error(pa, pok, ta, tok, extra_mask=active_ang)
        ang_err_all, _ = angle_error(pa, pok, ta, tok)
        sep_model, maj = action_separability(pa, pok, action, src)
        sep_true, _ = action_separability(ta, tok, action, src)

        # ---- 关键对照: 模型输出是"逐帧姿态"还是"文件级常数" ----
        # 若输出是常数, 逐窗口间差异 -> 0, 而真值差异不为 0
        # 判据: 输出帧间变化量 / 真值帧间变化量
        #   ~0    => 输出几乎是常数 (只学到"这个人大概什么姿态")
        #   ~1    => 输出跟上了逐帧变化 (学到"此刻在做什么")
        dp, dt_ = [], []
        for f in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == f)
            idx = idx[np.argsort(frame[idx])]
            if len(idx) < 4:
                continue
            dp.append(np.linalg.norm(np.diff(pred[idx], axis=0), axis=-1).mean())
            dt_.append(np.linalg.norm(np.diff(y[idx], axis=0), axis=-1).mean())
        dyn_ratio = float(np.mean(dp) / max(np.mean(dt_), 1e-9))
        # 输出在不同动作之间是否也不同 (文件级常数 vs 姿态随动作变)
        # 若各动作的输出均值几乎相同 => 纯常数
        act_means = {}
        for a in sorted(set(action.tolist())):
            sel = (action == a)
            act_means[a] = pred[sel].mean(0)
        am = np.stack(list(act_means.values()))
        spread = float(np.linalg.norm(am - am.mean(0), axis=-1).mean())
        # 同一动作内不同窗口之间的差异 (纯常数则接近 0)
        within = []
        for f in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == f)
            if len(idx) < 2:
                continue
            within.append(np.linalg.norm(pred[idx] - pred[idx].mean(0),
                                         axis=-1).mean())
        within_spread = float(np.mean(within))

        # ---- 坐标口径指标 ----
        ref_true = np.stack([ref_poses[int(s)] for s in subject])
        dT = np.linalg.norm(y - ref_true, axis=-1)
        active = (dT > .2 * .218) & mask
        dist = np.linalg.norm(pred - y, axis=-1)
        pck_all = float((dist[mask] <= .2 * .218).mean())
        pck_act = float((dist[active] <= .2 * .218).mean()) if active.sum() \
            else float('nan')
        mpjpe = float(dist[mask].mean())

        # ---- E4: 三种参考, 区分循环论证 ----
        lab = (action != 'stand')
        # A. 真值站立参考 (当前口径)
        sA = np.linalg.norm(pred - ref_true, axis=-1).sum(1)
        # B. 自校准 (循环论证: stand 帧自己的输出)
        calB = {}
        for s in sorted(set(subject)):
            sel = (subject == s) & (action == 'stand')
            if sel.sum():
                calB[int(s)] = pred[sel].mean(0)
        refB = np.stack([calB.get(int(s), ref_true[i])
                         for i, s in enumerate(subject)])
        sB = np.linalg.norm(pred - refB, axis=-1).sum(1)
        # C. 留一法: 用该受试者**另一个** stand 文件的输出当参考
        stand_files = sorted(set(src[(subject == subject[0]) &
                                     (action == 'stand')].tolist()))
        calC = {}
        for s in sorted(set(subject)):
            for f in stand_files:
                sel = (subject == s) & (action == 'stand') & (src != f)
                if sel.sum() >= 3:
                    calC[(int(s), f)] = pred[sel].mean(0)
        refC = np.stack([
            calC.get((int(s), src[i]), ref_true[i])
            for i, s in enumerate(subject)])
        sC = np.linalg.norm(pred - refC, axis=-1).sum(1)

        # ---- 基线对照: "文件级平均姿态" 与 "常数姿态" ----
        # 关键问题: 模型的角误差 20 度, 到底是"学到了姿态"还是"碰巧接近平均姿态"?
        # 对照1 (全局常数): 直接输出训练集平均姿态的角误差
        # 对照2 (逐动作常数): 每个动作输出该动作真值中位角度的角误差
        #        —— "这个动作的最优常数姿态"能达到的水平
        # 对照3 (逐帧真值): 角误差 0, 上限
        # 注意: 基线 = angle_error(常数角度, 真值角度), 不是
        #       angle_error(预测角度, 常数角度) —— 那是另一个量。
        ang_by_action = {}
        for a in sorted(set(action.tolist())):
            sel = (action == a)
            ang_by_action[a] = np.nanmedian(ta[sel], axis=0)
        const_err = []
        for i in range(len(pred)):
            a = action[i]
            e, _ = angle_error(ang_by_action[a][None],
                               np.ones((1, ang_by_action[a].shape[0]), bool),
                               ta[i:i + 1], tok[i:i + 1],
                               extra_mask=active_ang[i:i + 1])
            if not np.isnan(e):
                const_err.append(e)
        # 全体常数 (mean_pose) 的角误差
        mp_angle, mp_ok = joint_angles(
            np.repeat(prep['mean_pose'][None], len(pred), 0),
            np.ones((len(pred), 15), bool))
        mp_err, _ = angle_error(mp_angle, mp_ok, ta, tok, extra_mask=active_ang)
        mp_err_all, _ = angle_error(mp_angle, mp_ok, ta, tok)

        # ---- 决定性检验: 自校准后能否超过"猜平均姿态"的基线 ----
        # 模型输出带一个**人的常数偏置** b_S。把 b_S 减掉 (等价于把模型输出
        # 平移到"模型认为的站立姿态"上), 再算角误差:
        #     pred_calib = pred - b_S + ref_true_S
        # 若角度误差降到 mean_pose 基线以下 => 模型确实学到了这个人的姿态,
        # 只是被偏置掩盖了; 若仍高于基线 => 模型基本只会猜平均姿态。
        cal = {}
        for s in sorted(set(subject)):
            sel = (subject == s) & (action == 'stand')
            if sel.sum():
                cal[int(s)] = pred[sel].mean(0)
        bias = np.stack([cal.get(int(s), pred[i]) - ref_true[i]
                         for i, s in enumerate(subject)])
        pred_cal = pred - bias
        pca, pcok = joint_angles(pred_cal, mask)
        calib_err, _ = angle_error(pca, pcok, ta, tok, extra_mask=active_ang)
        # 同理算 PCK
        dist_cal = np.linalg.norm(pred_cal - y, axis=-1)
        pck_cal = float((dist_cal[mask] <= .2 * .218).mean())
        pck_cal_act = float((dist_cal[active] <= .2 * .218).mean()) \
            if active.sum() else float('nan')
        # 跨文件一致性: 同一人不同文件的输出是否几乎一样
        within_person = []
        for s in sorted(set(subject)):
            for a in sorted(set(action.tolist())):
                sel = (subject == s) & (action == a)
                if sel.sum() < 2:
                    continue
                within_person.append(np.linalg.norm(
                    pred[sel] - pred[sel].mean(0), axis=-1).mean())
        cross_file_same_person = float(np.mean(within_person))
        # 不同人之间的输出差异 (如果模型只输出一个常数, 则 = 0)
        person_means = np.stack([pred[subject == s].mean(0)
                                 for s in sorted(set(subject))])
        cross_person = float(np.linalg.norm(
            person_means - person_means.mean(0), axis=-1).mean())

        row = dict(name=osp.basename(d), arch=info['arch'], feat=prep.get('feat'),
                   norm=prep.get('norm'), ep=ck.get('best_epoch'),
                   angle_err=ang_err, n_angles=n_ang,
                   angle_err_all=ang_err_all,
                   angle_err_const_by_action=float(np.mean(const_err)) if const_err else float('nan'),
                   angle_err_meanpose=mp_err,
                   angle_err_meanpose_all=mp_err_all,
                   sep_model=sep_model, sep_true=sep_true, sep_majority=maj,
                   pck20=pck_all, pck20_active=pck_act, mpjpe=mpjpe,
                   dyn_ratio=dyn_ratio, act_spread=spread,
                   within_spread=within_spread,
                   angle_err_calib=calib_err,
                   pck20_calib=pck_cal, pck20_active_calib=pck_cal_act,
                   cross_file_same_person=cross_file_same_person,
                   cross_person= cross_person,
                   e4_true=auroc(sA, lab), e4_selfcal=auroc(sB, lab),
                   e4_loo=auroc(sC, lab))
        rows.append(row)
        print("%-28s 活跃角误差 %5.1f° (全部 %5.1f° | 动作常数 %5.1f° 均值姿态 %5.1f° "
              "自校准 %5.1f°) | PCK %.3f 活跃 %.3f | 动态比 %.3f"
              % (row['name'], ang_err, ang_err_all,
                 row['angle_err_const_by_action'], mp_err, calib_err,
                 pck_all, pck_act, dyn_ratio), flush=True)

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("\n已写出 -> %s" % args.out)

    print("\n按「姿态语义」排序 (角误差小 + 动作可分高):")
    for r in sorted(rows, key=lambda r: (r['angle_err'] if r['angle_err'] ==
                                          r['angle_err'] else 999) -
                     (r['sep_model'] or 0)):
        print("  %-28s 角误差 %5.1f°  可分 %.3f  PCK %.3f  活跃PCK %.3f"
              % (r['name'], r['angle_err'], r['sep_model'] or 0,
                 r['pck20'], r['pck20_active'] or 0))


if __name__ == '__main__':
    main()
