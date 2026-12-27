"""Setting 1 v4 最终结果汇总: v4b(核心帧模板+动作rest模板+低置信度回退) 与 v6(文件相对特征)
按 val 选出的权重 w=0.3 集成, 再按 val 选出的 λ=0.05 与 A 组回归融合; 输出最终指标/分解/对比图."""
import os.path as osp
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

RES = r'D:\WiFi-CSI\results'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(r'D:\WiFi-CSI\cv_csi\new_tata')
    REF = T.standing_ref_poses(recs); M.REF = REF
    a = np.load(osp.join(RES, 'setting1_v4b_preds.npz'), allow_pickle=True)
    b = np.load(osp.join(RES, 'setting1_v6c_preds.npz'), allow_pickle=True)
    av = np.load(osp.join(RES, 'preds_val_A_group.npz'), allow_pickle=True)
    at = np.load(osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'),
                 allow_pickle=True)
    assert (a['f_val'] == b['f_val']).all() and (a['e_val'] == b['e_val']).all()
    assert (a['f'] == b['f']).all() and (a['e'] == b['e']).all()
    w = 0.3
    lam = 0.05
    Pv_ens = (1 - w) * a['P_val'] + w * b['P_val']
    Pt_ens = (1 - w) * a['P'] + w * b['P']
    amap = {(str(av['src'][i]), int(av['frame'][i])): i for i in range(len(av['src']))}
    idxv = np.array([amap[(str(ff), int(ee))] for ff, ee in zip(a['f_val'], a['e_val'])])
    PAv = av['pred'][idxv].astype('float32')
    amap = {(str(at['src'][i]), int(at['frame'][i])): i for i in range(len(at['src']))}
    idxt = np.array([amap[(str(ff), int(ee))] for ff, ee in zip(a['f'], a['e'])])
    PAt = at['pred'][idxt].astype('float32')
    Pv = (1 - lam) * Pv_ens + lam * PAv
    Pt = (1 - lam) * Pt_ens + lam * PAt
    lines = []

    def log(x=''):
        print(x); lines.append(x)

    def fm(P, Y, Mk, S):
        return M.eval_combined(P, Y, Mk, S, REF)

    log('=== Setting 1 v4 最终方法 (val 选 w=%.1f, λ=%.2f) ===' % (w, lam))
    log('val : PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % tuple(
        fm(Pv, a['Y_val'], a['M_val'], a['S_val'])[k] for k in
        ('pck', 'mpjpe', 'ang', 'ang_all', 'e1', 'e3')))
    rt = fm(Pt, a['Y'], a['M'], a['S'])
    log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % tuple(
        rt[k] for k in ('pck', 'mpjpe', 'ang', 'ang_all', 'e1', 'e3')))
    log('  受试者:')
    for subj in (1, 2, 3):
        m = a['S'] == subj
        rr = fm(Pt[m], a['Y'][m], a['M'][m], a['S'][m])
        log('    subj%d n=%3d PCK %.4f MPJPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
            subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3']))
    log('  逐动作:')
    for act in sorted(set(a['y'].tolist())):
        m = a['y'] == act
        rr = fm(Pt[m], a['Y'][m], a['M'][m], a['S'][m])
        log('    %-22s n=%3d PCK %.3f MPJPE %.4f angA %.1f E1 %.3f E3 %.3f' % (
            act, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1'], rr['e3']))

    # 对比图
    rows = [
        ('mean-pose', .8320, .0301, 34.23, .000, .159),
        ('A组回归', .8080, .0300, 24.54, .564, .513),
        ('v1模板融合', .8462, .0252, 23.96, .510, .448),
        ('v3模板', .8609, .0238, 22.94, .477, .394),
        ('v3融合', .8654, .0230, 22.48, .494, .441),
        ('v4核心帧模板', .8714, .0229, 19.16, .627, .504),
        ('v4b回退模板', .8941, .0205, 20.19, .559, .463),
        ('v6文件相对特征', .8823, .0230, 18.18, .664, .568),
        ('v4最终集成融合', rt['pck'], rt['mpjpe'], rt['ang'], rt['e1'], rt['e3']),
    ]
    names = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    colors = ['#90a4ae', '#1565c0', '#5c6bc0', '#6a1b9a', '#8e24aa',
              '#ef6c00', '#e65100', '#2e7d32', '#c62828']
    for ax, (idx, title, fmt) in zip(axes, (
            (1, 'PCK@20 (越高越好) ↑', '%.4f'), (2, 'MPJPE (越低越好) ↓', '%.4f'),
            (4, '活跃关节 PCK E3 (越高越好) ↑', '%.3f'))):
        vals = [r[idx] for r in rows]
        bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1])
        for bi, v in zip(bars, vals[::-1]):
            ax.text(v + (max(vals) * 0.01), bi.get_y() + bi.get_height() / 2,
                    fmt % v, va='center', fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.grid(axis='x', alpha=.3)
    fig.suptitle('Setting 1 (官方随机文件 70/15/15) 优化历程 — test 653 窗', fontsize=14)
    fig.tight_layout()
    fig.savefig(osp.join(RES, 'Setting1v4优化_对比图.png'), dpi=140)
    plt.close(fig)

    # 保存最终预测 (给绘图脚本)
    np.savez_compressed(osp.join(RES, 'setting1_v4_final_preds.npz'),
                        P=Pt.astype('float32'), P_tpl=Pt_ens.astype('float32'),
                        P_val=Pv.astype('float32'), Y=a['Y'], M=a['M'], S=a['S'],
                        f=a['f'], e=a['e'], y=a['y'], file_pred=a['file_pred'],
                        active=a['active'], lam=lam, w=w)
    np.savez_compressed(osp.join(RES, 'setting1_v4_final_tpl.npz'),
                        P=Pt_ens.astype('float32'), Y=a['Y'], M=a['M'], S=a['S'],
                        f=a['f'], e=a['e'], y=a['y'])
    with open(osp.join(RES, 'setting1_v4_final.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
