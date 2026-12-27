"""Setting 1 优化结果预测图: 真值 / A 组回归 / 同人模板 / 融合(λ=0.2) 四联骨架对比。

输出 (默认 D:\\WiFi-CSI\\results\\setting1_preds_figs):
    逐文件 <受试者><动作>_<文件名>.png   1x4 四联骨架 (同一坐标范围)
    overview_9actions.png               9 类测试动作汇总 (行=动作, 列=方法)
    timeline_<文件>.png                 关节偏离量随时间变化 (真值/融合/模板/A组)
"""
import os
import os.path as osp
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
sys.path.insert(0, r'D:\WiFi-CSI\wiflow-repro\repo')
import train_wiflow_pose_ax210 as T   # noqa: E402
import plot_ax210_pose as P           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
BLEND = osp.join(RES, 'setting1_blend_preds.npz')
TPL = osp.join(RES, 'setting1_template_preds_max.npz')
ARG = osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz')
OUT = osp.join(RES, 'setting1_preds_figs')

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

C_GT = '#2e7d32'
C_A = '#1565c0'
C_TPL = '#6a1b9a'
C_BL = '#c62828'


def align(a_key, a_idx, f, e):
    idx = np.array([a_idx.get((str(fi), int(ei)), -1) for fi, ei in zip(f, e)])
    assert (idx >= 0).all(), 'A 组预测与模板未完全对齐: 缺失 %d' % int((idx < 0).sum())
    return idx


def pick_frame(Y, f, e, refs, S):
    """每个文件选一个代表帧: 偏离站立参考最大的帧 (stand 取中间帧)."""
    out = {}
    for fh in sorted(set(f.tolist())):
        fi = np.flatnonzero(f == fh)
        order = fi[np.argsort(e[fi])]
        ref = np.stack([refs[int(S[i])] for i in order])
        dev = np.linalg.norm(Y[order] - ref, axis=-1).max(1)
        if dev.max() < 0.2 * 0.218:
            out[fh] = order[len(order) // 2]
        else:
            out[fh] = order[int(dev.argmax())]
    return out


def panel(ax, kp, color, title):
    P.draw_skel(ax, kp, color)
    ax.set_title(title, fontsize=10)
    ax.set_aspect('equal')
    ax.axis('off')


def bounds(ks):
    allp = np.stack(ks)
    return (allp[..., 0].min() - .03, allp[..., 0].max() + .03,
            allp[..., 1].min() - .03, allp[..., 1].max() + .03)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--blend', default=BLEND)
    ap.add_argument('--tpl', default=TPL)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    b = np.load(args.blend, allow_pickle=True)
    t = np.load(args.tpl, allow_pickle=True)
    a = np.load(ARG, allow_pickle=True)
    P_bl = b['P_sub'] if 'P_sub' in b.files else b['P']
    Y, M, S, f, e = b['Y'], b['M'], b['S'], b['f'], b['e']
    P_tpl = t['P']
    assert (t['f'] == f).all() and (t['e'] == e).all()
    a_idx = {(str(s), int(fr)): i for i, (s, fr) in enumerate(zip(a['src'], a['frame']))}
    ai = align(None, a_idx, f, e)
    P_a = a['pred'][ai]
    assert np.allclose(Y, a['Y'][ai], atol=1e-4)
    recs0 = T.load_records(NEW)
    if 'y' in t.files:
        y_lab = t['y']
    else:
        rmap0 = {r['file']: r for r in recs0}
        y_lab = np.array([rmap0[str(ff)]['action'] for ff in f])
    bl_label = '融合(逐受试者λ)' if 'P_sub' in b.files else ('融合 λ=%.2f' % float(b['lam']))

    recs = T.load_records(NEW)
    refs = T.standing_ref_poses(recs)
    rep = pick_frame(Y, f, e, refs, S)

    # ---------------- 逐文件四联骨架 ----------------
    for fh in sorted(rep):
        i = rep[fh]
        ks = [Y[i], P_a[i], P_tpl[i], P_bl[i]]
        x0, x1, y0, y1 = bounds(ks)
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
        names = ['真值', 'A组回归', 'Setting1模板', bl_label]
        cols = [C_GT, C_A, C_TPL, C_BL]
        for ax, kp, nm, c in zip(axes, ks, names, cols):
            panel(ax, kp, c, nm)
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        fig.suptitle('Setting 1 %s 受试者%d  %s  帧%d  (%s)'
                     % (args.tag, int(S[i]), fh.replace('.npz', ''), int(e[i]), '骨架对比'),
                     fontsize=13)
        fig.tight_layout()
        fig.savefig(osp.join(out_dir, 's1_fig__%s.png' % fh.replace('.npz', '')), dpi=130)
        plt.close(fig)

    # ---------------- 9 类动作汇总 ----------------
    actions = sorted(set(y_lab.tolist()))
    fig, axes = plt.subplots(len(actions), 4, figsize=(12.5, 3.1 * len(actions)))
    for r, act in enumerate(actions):
        cand = [fh for fh in sorted(rep) if fh.startswith('1') or fh.startswith('2') or fh.startswith('3')]
        # 该动作下选代表帧 (真值偏离最大)
        fh = [x for x in cand if str(y_lab[rep[x]]) == act][0]
        i = rep[fh]
        ks = [Y[i], P_a[i], P_tpl[i], P_bl[i]]
        x0, x1, y0, y1 = bounds(ks)
        names = ['真值', 'A组回归', 'Setting1模板', '融合']
        cols = [C_GT, C_A, C_TPL, C_BL]
        for c_i, (kp, nm, c) in enumerate(zip(ks, names, cols)):
            ax = axes[r, c_i]
            panel(ax, kp, c, '%s' % nm if r == 0 else '')
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
            if c_i == 0:
                ax.set_title('%s (%s)\n真值' % (T.ACTION_CN.get(act, act), fh.replace('.npz', '')),
                             fontsize=10)
    fig.suptitle('Setting 1 %s 优化: 测试集 9 类动作 骨架对比 (代表帧)' % args.tag, fontsize=14)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, 'overview_9actions.png'), dpi=120)
    plt.close(fig)

    # ---------------- 时间序列: 活跃文件关节偏离量 ----------------
    picks = ['3sit_1.npz', '1left_and_right_walk3.npz', '2lie1.npz', '1both_lift_2.npz']
    for fh in picks:
        if fh not in rep:
            continue
        fi = np.flatnonzero(f == fh)
        order = fi[np.argsort(e[fi])]
        refv = np.stack([refs[int(S[i])] for i in order])
        dev = lambda X: np.linalg.norm(X[order] - refv, axis=-1).mean(1)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(e[order], dev(Y), '-', color=C_GT, lw=2.4, label='真值')
        ax.plot(e[order], dev(P_a), '-', color=C_A, lw=1.8, label='A组回归')
        ax.plot(e[order], dev(P_tpl), '-', color=C_TPL, lw=1.8, label='Setting1模板')
        ax.plot(e[order], dev(P_bl), '-', color=C_BL, lw=2.0, label=bl_label)
        ax.axhline(0.2 * 0.218, color='gray', ls='--', lw=1, label='活跃阈值 0.2×躯干')
        ax.set_xlabel('帧'); ax.set_ylabel('平均关节偏离 (相对站立参考)')
        ax.set_title('%s  关节偏离时间序列' % fh.replace('.npz', ''), fontsize=12)
        ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(osp.join(out_dir, 'timeline_%s.png' % fh.replace('.npz', '')), dpi=130)
        plt.close(fig)

    print('figs ->', out_dir)
    print(len(os.listdir(out_dir)), 'files')


if __name__ == '__main__':
    main()
