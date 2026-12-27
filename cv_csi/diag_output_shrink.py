"""诊断: 为什么视频里"真正运动时模型预测的还是站立"。

量化三件事:
  1. 输出相对站立的偏离幅度 vs 真值偏离幅度 (E1 幅度比 / 逐动作)
  2. 偏离方向对不对 (E2 方向余弦)
  3. 如果只是"幅度收缩", 后处理把偏离放大 s 倍能不能救回指标
     (s 扫描: s=0 相当于猜各自站立参考, s=1 原样, s>1 放大)

用法: python diag_output_shrink.py <结果目录> [--data new_tata]
"""
import argparse
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T  # noqa: E402


def metrics(pred, Y, mask, refv, thr=.2 * .218):
    m = T.metric_summary(pred, Y, mask)
    pa, pok = T.joint_angles(pred, mask)
    ta, tok = T.joint_angles(Y, mask)
    ae_all, n_all = T.angle_error(pa, pok, ta, tok)
    dT = np.linalg.norm(Y - refv, axis=-1)
    dP = np.linalg.norm(pred - refv, axis=-1)
    act = (dT > thr) & mask
    e1 = float(dP[mask].mean() / max(dT[mask].mean(), 1e-9))
    den = np.maximum(dP[act] * dT[act], 1e-9)
    e2 = float((np.sum((pred - refv) * (Y - refv), -1)[act] / den).mean()) if act.any() else float('nan')
    dist = np.linalg.norm(pred - Y, axis=-1)
    e3 = float((dist[act] <= thr).mean()) if act.any() else float('nan')
    return dict(pck=m['pck20'], mpjpe=m['mpjpe'], ang=ae_all, e1=e1, e2=e2, e3=e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('result_dir')
    ap.add_argument('--data', default=r'D:\WiFi-CSI\cv_csi\new_tata')
    args = ap.parse_args()

    d = np.load(osp.join(args.result_dir, 'preds_test.npz'), allow_pickle=True)
    pred, Y, mask = d['pred'], d['Y'], d['mask']
    action, subject = d['action'], d['subject']
    records = T.load_records(args.data)
    ref = T.standing_ref_poses(records)
    refv = np.stack([ref[int(s)] for s in subject])

    # 自校准原点: 模型自己在该受试者 stand 文件上的输出均值
    cal = T.self_calib_ref(pred, subject, action)
    c0 = np.stack([cal[int(s)] for s in subject])
    # 自校准: 预测偏离 = pred - cal (原点错位被消掉, 原点对齐真值 ref)
    pred_cal = refv + (pred - c0)
    # 再叠一个全局幅度系数 s: 相对该受试者站立输出(cal)的偏离放大 s 倍
    #   s=0 -> 输出 = 真值 ref (猜各自站立参考)
    #   s=1 -> 自校准后的预测
    #   s>1 -> 把"收缩"的偏离放大

    print("样本 %d | 受试者 %s | 动作 %d 类" % (len(Y), sorted(set(subject.tolist())),
                                              len(set(action.tolist()))))
    print("\n[1] 偏离幅度/方向 (原样预测, 未校准):")
    m0 = metrics(pred, Y, mask, refv)
    print("  E1 幅度比 %.3f   E2 方向余弦 %.3f   PCK %.4f  MPJPE %.4f  角误差 %.1f°  E3 %.4f"
          % (m0['e1'], m0['e2'], m0['pck'], m0['mpjpe'], m0['ang'], m0['e3']))
    m1 = metrics(pred_cal, Y, mask, refv)
    print("[2] 自校准后 (pred - cal + ref):")
    print("  E1 幅度比 %.3f   E2 方向余弦 %.3f   PCK %.4f  MPJPE %.4f  角误差 %.1f°  E3 %.4f"
          % (m1['e1'], m1['e2'], m1['pck'], m1['mpjpe'], m1['ang'], m1['e3']))

    print("\n[3] 逐动作 E1 幅度比 (原样 / 自校准) 及活跃关节占比:")
    dT = np.linalg.norm(Y - refv, axis=-1)
    dP = np.linalg.norm(pred - refv, axis=-1)
    dPc = np.linalg.norm(pred_cal - refv, axis=-1)
    act = (dT > .2 * .218) & mask
    for a in sorted(set(action.tolist())):
        i = action == a
        print("  %-20s 原样 %.3f  自校 %.3f  真值偏离均值 %.4f  预测偏离均值 %.4f  活跃关节 %.1f%%"
              % (a, dP[i][mask[i]].mean() / max(dT[i][mask[i]].mean(), 1e-9),
                 dPc[i][mask[i]].mean() / max(dT[i][mask[i]].mean(), 1e-9),
                 dT[i][mask[i]].mean(), dPc[i][mask[i]].mean(),
                 100 * act[i].sum() / max(mask[i].sum(), 1)))

    print("\n[4] 幅度缩放扫描 (把自校准偏离 (pred-cal) 乘 s):")
    print("  %4s %8s %10s %10s %10s %8s %8s"
          % ('s', 'PCK@20', 'MPJPE', '角误差°', 'E3活跃PCK', 'E1', 'E2'))
    for s in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        ps = refv + s * (pred_cal - refv)
        mm = metrics(ps, Y, mask, refv)
        print("  %4.1f %8.4f %10.4f %10.1f %10.4f %8.3f %8.3f"
              % (s, mm['pck'], mm['mpjpe'], mm['ang'], mm['e3'], mm['e1'], mm['e2']))

    print("\n[5] 对照: 真值自身的 E1/E2 (应为 1.000/1.000)")
    mT = metrics(Y, Y, mask, refv)
    print("  E1 %.3f  E2 %.3f" % (mT['e1'], mT['e2']))


if __name__ == '__main__':
    main()
