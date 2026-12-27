"""区分两种"输出像常数"的原因:

    H-A  输出真的**收敛到人级姿态** (学对了): 跨动作差异应该 >> 同动作内噪声
    H-B  输出**幅度被压得太小**, 整体接近一个常数, 动作信号被噪声淹没:
          跨动作差异 ≈ 同动作内噪声, 且都远小于真值的动作幅度

判据:
  1) 输出幅度 vs 真值幅度:   mean|dP| / mean|dT|   (E1, 已有的)
     H-A: 接近 1  (幅度对)
     H-B: 远小于 1 (幅度被压扁)
  2) 归一化后的可分性: 把每个窗口的输出**减去该窗口所属文件的均值**
     (去掉文件级偏置), 再看跨动作散布 / 同动作内散布。
     H-A: 去掉文件级偏置后, 跨动作差异应该**变大** (因为动作差异被保留)
     H-B: 去掉后仍然打不开 (因为动作幅度本身就没学到)
  3) 同一动作的输出方差 vs 不同动作的输出方差, 在**去文件偏置后**的对比

如果 (2) 显示去掉文件级偏置后跨动作散布显著上升, 说明模型**确实学到了
动作差异**, 只是被"人级偏置 + 幅度压缩"掩盖了 —— 那就应该用去偏置后的输出去评估,
而不是说模型只会猜平均姿态。
"""
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402


def spread_stats(pred, action, src, tag):
    """(跨动作散布 / 同动作内散布) 的比值。"""
    # 去文件级偏置: 每个窗口减去它所属文件的输出均值
    pm = pred.copy()
    for f in sorted(set(src.tolist())):
        sel = src == f
        pm[sel] = pm[sel] - pm[sel].mean(0)
    out = {}
    for name, p in (('原始', pred), ('去文件偏置', pm)):
        means = {a: p[action == a].mean(0)
                 for a in sorted(set(action.tolist()))}
        am = np.stack(list(means.values()))
        across = float(np.linalg.norm(am - am.mean(0), axis=-1).mean())
        within = []
        for a in means:
            sel = action == a
            if sel.sum() > 1:
                within.append(np.linalg.norm(p[sel] - means[a], axis=-1).mean())
        out[name] = (across, float(np.mean(within)),
                     across / max(np.mean(within), 1e-9))
    return out


def main():
    runs = sys.argv[1:] or [r'D:\WiFi-CSI\results\wiflow_ax210_native_ampdiff']
    records = T.load_records(T.DATA)
    train_recs, val_recs, test_recs = T.split_scheme_b(records)
    ref_poses = T.standing_ref_poses(records)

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

        ds = T.SeqDataset(test_recs, prep, dual=dual)
        ds.attach(prep)
        pred, y, mask = T.predict(model, ds, dual=dual)
        action = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        subject = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        src = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])

        ref = np.stack([ref_poses[int(s)] for s in subject])
        dT = np.linalg.norm(y - ref, axis=-1)
        dP = np.linalg.norm(pred - ref, axis=-1)
        act = (dT > .2 * .218) & mask

        print("\n" + "=" * 84)
        print("%s" % osp.basename(d))
        print("=" * 84)
        print("  1) 幅度:  mean|dP| / mean|dT| (活跃关节) = %.3f"
              % (dP[act].mean() / max(dT[act].mean(), 1e-12)))
        print("     全部关节 mean|dP|=%.4f  mean|dT|=%.4f  比值 %.3f"
              % (dP[mask].mean(), dT[mask].mean(),
                 dP[mask].mean() / max(dT[mask].mean(), 1e-12)))

        st = spread_stats(pred, action, src, 'x')
        print("  2) 散布比 (跨动作散布 / 同动作内散布):")
        for name, (across, within, ratio) in st.items():
            print("     %-14s 跨动作 %.4f  同动作内 %.4f  比值 %.3f"
                  % (name, across, within, ratio))
        gain = st['去文件偏置'][2] / max(st['原始'][2], 1e-9)
        print("     -> 去文件偏置后比值变成 %.2f 倍" % gain)
        if gain > 1.15:
            print("     判读: 跨动作差异**被文件级偏置掩盖了**, 模型确实学到了动作差异")
        elif gain < 0.95:
            print("     判读: 去偏置后反而更差, 说明动作差异本身就没学到 (幅度被压扁)")
        else:
            print("     判读: 去偏置影响不大, 输出本身就是'人级姿态'")

        # 3) 真值侧同样的统计 (上限参照)
        stt = spread_stats(y, action, src, 'x')
        print("  3) 真值侧的同样统计 (上限参照):")
        for name, (across, within, ratio) in stt.items():
            print("     %-14s 跨动作 %.4f  同动作内 %.4f  比值 %.3f"
                  % (name, across, within, ratio))
        print("  4) 逐动作: 输出均值到真值均值的距离 (跨动作应该能分开)")
        gm_p, gm_y = pred.mean(0), y.mean(0)
        for a in sorted(set(action.tolist())):
            sel = action == a
            print("     %-22s |pred均值-全体| %.4f   |真值均值-全体| %.4f"
                  % (a, np.linalg.norm(pred[sel].mean(0) - gm_p, axis=-1).mean(),
                     np.linalg.norm(y[sel].mean(0) - gm_y, axis=-1).mean()))


if __name__ == '__main__':
    main()
