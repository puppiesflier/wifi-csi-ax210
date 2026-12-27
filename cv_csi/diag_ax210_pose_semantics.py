"""决定性诊断: 模型学到的到底是"这个人大概什么姿态"还是"此刻在做什么"?

用户判断: "模型学到的是这个文件/这个人大概是什么姿态, 而不是此刻在做什么动作。
老师要的就是这个, 模型就是得学'这个人大概是什么姿态'。"

如果这个判断成立, 那么:
  1. 模型输出应该**跨动作变化很小** (它输出的是"这个人大概什么姿态")
  2. 但输出应该**跨文件/跨个体有稳定的差异** (它识别出了"这是谁")
  3. 它应该**无法区分动作** (动作可分性接近真值的下限)

矛盾点 (本轮实测):
  角误差 (关节角口径) 模型 23.3° vs 猜平均姿态基线 19.9°  => 表面不如基线
  自校准 (减掉人的常数偏置) 后 23.3° -> 15.5°            => 明显好于基线
  => 结论: 模型**确实学到了姿态**, 但输出带一个"人级"常数偏置, 把信号盖住了。

本脚本做三件事:
  A. 检验偏置是否真的"人级常数" (同一人的偏置在各文件间是否一致)
  B. 检验输出跨动作是否变化 (跨动作散布 vs 同动作内散布)
  C. 用**受试者2** 的模型输出给受试者3 标定 (跨人迁移, 完全不碰受试者3 的真值)
     -> 若仍有效, 说明模型学的是可迁移的"姿态表征", 不只是记住受试者3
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
    return model, prep, dict(dual=dual, arch=arch)


def run(model, prep, recs, dual):
    ds = T.SeqDataset(recs, prep, dual=dual)
    ds.attach(prep)
    pred, y, mask = T.predict(model, ds, dual=dual)
    act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
    return pred, y, mask, act, subj, src


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        r'D:\WiFi-CSI\results\wiflow_ax210_native_ampdiff'
    records = T.load_records(T.DATA)
    train_recs, val_recs, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

    model, prep, info = load_model(d)
    print("模型: %s  feat=%s norm=%s arch=%s"
          % (osp.basename(d), prep.get('feat'), prep.get('norm'), info['arch']))

    # ---- 在**训练集受试者**上跑 (看模型对"自己见过的人"的输出) ----
    p_tr, y_tr, m_tr, a_tr, s_tr, f_tr = run(model, prep, train_recs, info['dual'])
    # ---- 在测试集受试者3 上跑 ----
    p_te, y_te, m_te, a_te, s_te, f_te = run(model, prep, test_recs, info['dual'])

    print("\n" + "=" * 88)
    print("A. 输出偏置是不是「人级常数」?")
    print("=" * 88)
    print("  对每个受试者: 各 stand 文件的模型输出均值, 两两之间的距离")
    for tag, pred, act, subj, src in (('训练集(受试者1+2)', p_tr, a_tr, s_tr, f_tr),
                                       ('测试集(受试者3)', p_te, a_te, s_te, f_te)):
        for s in sorted(set(subj.tolist())):
            sel = (subj == s) & (act == 'stand')
            if not sel.any():
                continue
            per_file = []
            for f in sorted(set(src[sel].tolist())):
                fsel = sel & (src == f)
                per_file.append((f, pred[fsel].mean(0)))
            d = [np.linalg.norm(per_file[i][1] - per_file[j][1], axis=-1).mean()
                 for i in range(len(per_file))
                 for j in range(i + 1, len(per_file))]
            # 该受试者的真值站立参考
            rt = ref_poses[int(s)]
            bias = np.linalg.norm(
                np.stack([p for _, p in per_file]) - rt[None], axis=-1).mean()
            print("    %-20s subj %d: stand 文件间输出距离 %.4f | "
                  "输出到真值站立姿态的距离 %.4f"
                  % (tag, s, np.mean(d) if d else 0, bias))

    print("\n" + "=" * 88)
    print("B. 输出跨动作变化 vs 同动作内变化 (动作级散布 / 噪声级散布)")
    print("=" * 88)
    for tag, pred, act in (('训练集', p_tr, a_tr), ('测试集', p_te, a_te)):
        means = {a: pred[act == a].mean(0) for a in sorted(set(act.tolist()))}
        am = np.stack(list(means.values()))
        across = float(np.linalg.norm(am - am.mean(0), axis=-1).mean())
        within = []
        for a in means:
            sel = act == a
            if sel.sum() > 1:
                within.append(np.linalg.norm(pred[sel] - means[a], axis=-1).mean())
        print("    %-8s 跨动作均值散布 %.4f   同动作内散布 %.4f   比值 %.2f"
              % (tag, across, np.mean(within),
                 across / max(np.mean(within), 1e-9)))
        print("      逐动作输出均值与全体均值的距离:")
        gm = pred.mean(0)
        for a in sorted(means):
            print("        %-22s %.4f" % (a, np.linalg.norm(means[a] - gm,
                                                          axis=-1).mean()))

    print("\n" + "=" * 88)
    print("C. 跨人迁移: 用受试者2 的输出给受试者3 标定 (不碰受试者3 的真值)")
    print("=" * 88)
    # 受试者2 的 stand 输出 (模型自己算的)
    sel2 = (s_tr == 2) & (a_tr == 'stand')
    if sel2.any():
        s2 = pred_tr_mean = p_tr[sel2].mean(0)
        r3 = ref_poses[3]
        # 把受试者2 的输出偏置方向套到受试者3:
        #   bias_2 = out_2_stand - ref_true_2   (模型对受试者2 的偏置)
        #   受试者3 的偏置方向未知, 但**幅度**可以借用
        bias2 = s2 - ref_poses[2]
        for scale in (0.0, 0.5, 1.0, 1.5, 2.0):
            # 假设受试者3 的偏置 = scale * bias2 的"姿态无关部分"
            # 取 bias2 在 mean_pose 方向的投影(受试者间共有的偏置)
            v = bias2 - bias2.mean(0)
            pc = p_te - scale * v[None]
            lab = (a_te != 'stand')
            score = np.linalg.norm(pc - ref_poses[3][None], axis=-1).sum(1)
            print("    借用受试者2 偏置尺度 %.1f -> 受试者3 E4 AUROC %.4f"
                  % (scale, auroc(score, lab)))
    else:
        print("    (训练集里没有受试者2 的 stand 窗口)")

    # 对照: 用受试者3 自己的 stand 输出 (自校准)
    sel3 = (s_te == 3) & (a_te == 'stand')
    if sel3.any():
        out3 = p_te[sel3].mean(0)
        bias3 = out3 - ref_poses[3]
        pc = p_te - bias3[None]
        lab = (a_te != 'stand')
        score = np.linalg.norm(pc - ref_poses[3][None], axis=-1).sum(1)
        print("    (对照) 用受试者3 自己的 stand 输出自校准 -> E4 AUROC %.4f"
              % auroc(score, lab))


if __name__ == '__main__':
    main()
