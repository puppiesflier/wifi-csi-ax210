"""给 new_dual_ampdiff 的‘熟人’(受试者1, 训练集内) 出预测图 + 指标。

流程与 test 集一致: 同一模型同一预处理, 在受试者1 全部 36 个文件上滑窗预测。
画法沿用 plot_ax210_pose.py (真值绿 / 预测红, y 轴已翻转为正立)。
输出: results/wiflow_ax210_new_dual_ampdiff/figs_seen_subj1/
"""
import os
import os.path as osp
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
sys.path.insert(0, r'D:\WiFi-CSI\wiflow-repro\repo')
import train_wiflow_pose_ax210 as T  # noqa: E402
from make_video_ax210 import load_model  # noqa: E402
import plot_ax210_pose as P  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
CK = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'
OUT = osp.join(CK, 'figs_seen_subj1')


def main():
    recs_all = T.load_records(NEW)
    ref = T.standing_ref_poses(recs_all)
    recs = [r for r in recs_all if r['subject'] == 1]
    model, prep, info, ck = load_model(CK)
    ds = T.SeqDataset(recs, prep, dual=info['dual'])
    ds.attach(prep)
    pred, y, mask = T.predict(model, ds, dual=info['dual'])
    samples = ds.samples
    src = np.array([ds.records[ri]['file'] for ri, _, _ in samples])
    frame = np.array([en for _, _, en in samples])
    tsec = np.array([float(ds.records[ri]['ts'][en] - ds.records[ri]['ts'][0])
                     for ri, _, en in samples])
    action = np.array([ds.records[ri]['action'] for ri, _, _ in samples])
    subject = np.array([ds.records[ri]['subject'] for ri, _, _ in samples])

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(osp.join(OUT, 'preds_seen_subj1.npz'),
                        pred=pred, Y=y, mask=mask, src=src, frame=frame,
                        t=tsec, action=action, subject=subject)

    # ---- 指标 (与 test 表同口径) ----
    m = T.metric_summary(pred, y, mask)
    pa, pok = T.joint_angles(pred, mask)
    ta, tok = T.joint_angles(y, mask)
    ae, _ = T.angle_error(pa, pok, ta, tok)
    exc = T.excursion_metrics(pred, y, mask, ref, subject, action_labels=action)
    cal = T.self_calib_ref(pred, subject, action)
    excc = T.excursion_metrics(pred, y, mask, ref, subject, action_labels=action,
                               calib_ref=cal)
    print("受试者1 (seen, train) 窗口 %d" % m['n_windows'])
    print("  PCK@20 %.4f  MPJPE %.4f  全部角误差 %.2f°" % (m['pck20'], m['mpjpe'], ae))
    print("  自校 E1 %.3f  自校 E2 %.3f  活跃 PCK %.3f  自校 E4 %.3f"
          % (excc.get('amp_ratio', float('nan')),
             excc.get('dir_cos', float('nan')),
             exc.get('pck20_active', float('nan')),
             excc.get('auroc', float('nan'))))
    print()
    print("%-22s %6s %8s %8s %10s" % ('动作', '窗口', 'PCK@20', '自校E1', '活跃PCK'))
    print('-' * 62)
    for a in sorted(set(action.tolist())):
        i = action == a
        mm = T.metric_summary(pred[i], y[i], mask[i])
        ca = T.self_calib_ref(pred[i], subject[i], action[i])
        ec = T.excursion_metrics(pred[i], y[i], mask[i], ref, subject[i],
                                 action_labels=action[i], calib_ref=ca)
        ex = T.excursion_metrics(pred[i], y[i], mask[i], ref, subject[i],
                                 action_labels=action[i])
        print("%-22s %6d %8.4f %8.3f %10.4f"
              % (T.ACTION_CN.get(a, a), mm['n_windows'], mm['pck20'] or 0,
                 ec.get('amp_ratio', float('nan')),
                 ex.get('pck20_active', float('nan'))))

    # ---- 逐动作骨架对比图 (每动作 2 个样例, 取运动量最大的帧) ----
    acts = sorted(set(action.tolist()))
    for a in acts:
        idx = np.flatnonzero(action == a)
        best = []
        for f in sorted(set(src[idx].tolist())):
            fi = idx[src[idx] == f]
            step = np.linalg.norm(np.diff(y[fi], axis=0), axis=-1).mean(-1)
            if len(step) == 0:
                continue
            j = int(np.argmax(step))
            best.append((fi[j], step[j]))
        best.sort(key=lambda x: -x[1])
        for i, mv in best[:2]:
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            ax.invert_yaxis()
            P.draw_skel(ax, y[i], '#2e7d32', label='真值')
            P.draw_skel(ax, pred[i], '#c62828', label='预测')
            ax.set_title("%s  %s\n帧%d  运动量 %.4f"
                         % (T.ACTION_CN.get(a, a), src[i], frame[i], mv), fontsize=10)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.legend(loc='upper right', fontsize=8)
            fig.tight_layout()
            fig.savefig(osp.join(OUT, "%s__%s_%d.png"
                                 % (a, src[i].replace('.npz', ''), frame[i])),
                        dpi=130)
            plt.close(fig)

    # ---- 汇总图 ----
    fig, axes = plt.subplots(1, len(acts), figsize=(3.0 * len(acts), 3.4))
    if len(acts) == 1:
        axes = [axes]
    for ax, a in zip(axes, acts):
        ax.invert_yaxis()
        idx = np.flatnonzero(action == a)
        f = sorted(set(src[idx].tolist()))[0]
        fi = idx[src[idx] == f]
        j = len(fi) // 2
        P.draw_skel(ax, y[fi[j]], '#2e7d32', label='真值')
        P.draw_skel(ax, pred[fi[j]], '#c62828', label='预测')
        ax.set_title(T.ACTION_CN.get(a, a), fontsize=11)
        ax.set_aspect('equal')
        ax.axis('off')
    axes[0].legend(loc='upper right', fontsize=8)
    fig.suptitle("AX210 姿态复原: 真值 vs 预测 (受试者1 训练集内, 熟人)", fontsize=13)
    fig.tight_layout()
    fig.savefig(osp.join(OUT, 'summary_all_actions.png'), dpi=140)
    plt.close(fig)

    # ---- 时间序列: 偏离站立参考的幅度 (与 test 图同口径) ----
    refv = np.stack([ref[int(s)] for s in subject])
    motion_amt = {}
    for f in sorted(set(src.tolist())):
        idx = np.flatnonzero(src == f)
        idx = idx[np.argsort(tsec[idx])]
        dev = np.linalg.norm(y[idx] - refv[idx], axis=-1).mean(1)
        motion_amt[f] = float(dev.max() - dev.min())
    f = max(motion_amt, key=motion_amt.get)
    idx = np.flatnonzero(src == f)
    idx = idx[np.argsort(tsec[idx])]
    picks = [(4, '右腕'), (7, '左腕'), (10, '右膝'), (13, '左膝'),
             (11, '右踝'), (14, '左踝')]
    for suffix, with_cal in (('trend_timeline.png', False),
                             ('trend_timeline_calib.png', True)):
        fig, axes = plt.subplots(2, 3, figsize=(15, 7))
        for ax, (j, nm) in zip(axes.ravel(), picks):
            gt = np.linalg.norm(y[idx, j] - refv[idx, j], axis=-1)
            pr = np.linalg.norm(pred[idx, j] - refv[idx, j], axis=-1)
            ax.plot(tsec[idx], gt, '-', color='#2e7d32', lw=2.2, label='真值')
            ax.plot(tsec[idx], pr, '-', color='#c62828', lw=2.2, label='预测')
            if with_cal:
                bias = np.stack([cal[int(s)] - refv[i]
                                 for i, s in enumerate(subject)])
                pc = np.linalg.norm(pred - bias - refv, axis=-1)
                ax.plot(tsec[idx], pc[idx, j], '--', color='#1565c0',
                        lw=2.0, label='预测(自校准)')
            ax.set_title('%s 相对站立姿态的偏离' % nm, fontsize=11)
            ax.set_xlabel('时间 (s)')
            ax.legend(fontsize=8)
            ax.grid(alpha=.3)
        fig.suptitle("受试者1 (训练集内, 熟人)  关节偏离量的时间序列  文件: %s"
                     % f, fontsize=13)
        fig.tight_layout()
        fig.savefig(osp.join(OUT, suffix), dpi=140)
        plt.close(fig)

    print("\n出图 -> %s" % OUT)


if __name__ == '__main__':
    main()
