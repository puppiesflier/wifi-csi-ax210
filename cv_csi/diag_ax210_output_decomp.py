"""模型输出方差的分解 —— 回答"模型学到的是人级姿态还是动作级信息"。

上一版 diag_ax210_output_amplitude.py 有个统计错误: 测试集里每个动作基本
只有**一个**文件 (stand 87 窗口/1 文件、bend 87/1 文件...), 所以"去掉文件级
偏置"等于"去掉动作级均值", 跨动作散布必然归零 (真值侧也是 0 就是证据)。
必须用**训练集**(每个动作每人 2~3 个文件)才能把这两层分开。

方差分解 (在训练集上做):
    Var(pred) = Var(人) + Var(动作|人) + Var(文件|动作,人) + Var(帧|文件)
同样对真值做一遍, 得到"上限"。

判读:
    若 Var(动作|人) / 总方差 明显 > 0, 说明模型学到了动作级信息
    若 Var(帧|文件) 占比很高, 说明模型跟上了逐帧动态
    若 Var(人) 占比最高, 说明模型主要在认人

再加一项: **去人级偏置后**, 模型的动作可分性 (岭回归留一文件) 提升多少。
若提升显著 => 人级偏置把动作信号盖住了, 评估时必须去偏置。
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def variance_decomp(pred, action, subject, src, frame, tag):
    """把预测的方差拆成 人 / 动作|人 / 文件|动作人 / 帧|文件 四层。"""
    total = pred.reshape(len(pred), -1).var(0).sum()
    parts = {}
    # 人级
    pm = pred - np.stack([pred[subject == s].mean(0) for s in subject])
    parts['人'] = (pred.reshape(len(pred), -1).var(0).sum()
                   - pm.reshape(len(pm), -1).var(0).sum())
    # 动作|人
    rm = pm.copy()
    for s in sorted(set(subject.tolist())):
        for a in sorted(set(action[subject == s].tolist())):
            sel = (subject == s) & (action == a)
            rm[sel] = rm[sel] - rm[sel].mean(0)
    parts['动作|人'] = (pm.reshape(len(pm), -1).var(0).sum()
                        - rm.reshape(len(rm), -1).var(0).sum())
    # 文件|动作人
    qm = rm.copy()
    for f in sorted(set(src.tolist())):
        sel = src == f
        qm[sel] = qm[sel] - qm[sel].mean(0)
    parts['文件|动作人'] = (rm.reshape(len(rm), -1).var(0).sum()
                            - qm.reshape(len(qm), -1).var(0).sum())
    # 帧|文件
    parts['帧|文件'] = qm.reshape(len(qm), -1).var(0).sum()
    out = {k: (v / total if total > 0 else 0.0) for k, v in parts.items()}
    print("  %-22s 总方差 %.5f | 人 %.1f%%  动作|人 %.1f%%  "
          "文件|动作人 %.1f%%  帧|文件 %.1f%%"
          % (tag, total, out['人'] * 100, out['动作|人'] * 100,
             out['文件|动作人'] * 100, out['帧|文件'] * 100))
    return out


def action_sep(X, action, src, subject, title):
    """去人级偏置前后的动作可分性 (岭回归, 留一文件)。"""
    X = X.reshape(len(X), -1)
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-6)
    Xs = (X - mu) / sd
    Xs = np.c_[Xs, np.ones(len(Xs))]
    acts = sorted(set(action.tolist()))
    y = np.array([acts.index(a) for a in action])
    correct = n = 0
    for f in sorted(set(src.tolist())):
        te = src == f
        tr = ~te
        if len(set(y[tr].tolist())) < 2:
            continue
        Y = np.eye(len(acts))[y[tr]]
        W = np.linalg.solve(Xs[tr].T @ Xs[tr] + 10.0 * np.eye(Xs.shape[1]),
                            Xs[tr].T @ Y)
        correct += (Xs[te] @ W).argmax(1).__eq__(y[te]).sum()
        n += te.sum()
    acc = correct / n if n else float('nan')
    top = np.bincount(y).max() / len(y)
    maj = float(max(top, 1 - top))
    print("  %-22s 动作可分 %.3f  (多数类 %.3f)" % (title, acc, maj))
    return acc


def main():
    runs = sys.argv[1:] or [r'D:\WiFi-CSI\results\wiflow_ax210_native_ampdiff']
    records = T.load_records(T.DATA)
    train_recs, val_recs, test_recs = T.split_scheme_b(records)

    for d in runs:
        ck_path = osp.join(d, 'best_pose_model.pth')
        if not osp.exists(ck_path):
            print("[skip] %s" % d)
            continue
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

        print("\n" + "=" * 86)
        print("%s" % osp.basename(d))
        print("=" * 86)
        for tag, recs in (('训练集(受试1+2)', train_recs),
                          ('测试集(受试3)', test_recs)):
            ds = T.SeqDataset(recs, prep, dual=dual)
            ds.attach(prep)
            pred, y, mask = T.predict(model, ds, dual=dual)
            action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
            subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
            src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
            frame = np.array([en for _, _, en in ds.samples])
            print("\n  --- %s (%d 窗口) ---" % (tag, len(pred)))
            variance_decomp(pred, action, subject, src, frame, '预测')
            variance_decomp(y, action, subject, src, frame, '真值')
            # 去人级偏置前后的动作可分性
            action_sep(pred, action, src, subject, '预测(原始)')
            pm = pred - np.stack([pred[subject == s].mean(0) for s in subject])
            action_sep(pm, action, src, subject, '预测(去人级偏置)')
            action_sep(y, action, src, subject, '真值(上限)')


if __name__ == '__main__':
    main()
