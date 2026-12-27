"""Setting 1 v10 子模板可行性: 每动作 K 个子模板 (姿态聚类) 的上界与可选性测试 (val, 不碰 test).

对照 (val, 单平均模板):
    A 当前 v9          PCK 0.8954 E1 0.323 E3 0.326
    C oracle 动作+活跃  PCK 0.9140 E1 0.643 E3 0.476
本脚本:
    1) 构建每 (受试者,动作) 的 K 个子模板 (core 帧姿态 kmeans, 按偏离 REF 排序);
    2) oracle 选子模板 (选离真值最近的) -> 子模板路线理论上界;
    3) 可选性: 用 A 组回归预测选最近子模板 (reg_nn) / 按回归预测偏离量匹配簇 (reg_dev);
    4) 用 v6 预测门控 (pa>0.7) + 子模板 -> 真实配置下的 val 表现.
"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def kmeans_dev(poses, ref, k, iters=30):
    """按偏离 REF 排序的确定性 kmeans; 返回 (centroids (k,15,2), mean_dev (k,))."""
    dev = np.linalg.norm(poses - ref[None], axis=-1).mean(1)
    order = np.argsort(dev)
    n = len(poses)
    k = min(k, n)
    cent = np.stack([poses[order[int(i * n / k):int((i + 1) * n / k)]].mean(0) for i in range(k)])
    for _ in range(iters):
        d = ((poses[:, None] - cent[None]) ** 2).sum((-1, -2))
        lab = d.argmin(1)
        new = np.stack([poses[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    mdev = np.linalg.norm(cent - ref[None], axis=-1).mean(1)
    o = np.argsort(mdev)
    return cent[o], mdev[o]


def build_sub(recs, REF, K, tpl):
    """每 (sj, action) 的 K 个子模板 (来自 recs 的 core 帧; 缺失动作回退 tpl/REF)."""
    out = {}
    for sj in (1, 2, 3):
        acts = sorted(set(r['action'] for r in recs))
        for a in acts:
            if a == 'stand':
                fs_ = [r['kps'] for r in recs
                       if r['subject'] == sj and r['action'] == a]
                if not fs_:
                    t = tpl.get((sj, a), REF[sj])
                    out[(sj, a)] = (t[None], np.array([0.0]))
                    continue
                ps = np.concatenate(fs_)
                out[(sj, a)] = (ps.mean(0)[None], np.array([0.0]))
                continue
            ps = []
            for r in recs:
                if r['subject'] != sj or r['action'] != a:
                    continue
                cm = V4.core_mask(r['kps'], REF[sj], a)
                if cm.sum() > 0:
                    ps.append(r['kps'][cm])
            if not ps:
                t = tpl.get((sj, a), REF[sj])
                out[(sj, a)] = (t[None], np.array([float(np.linalg.norm(t - REF[sj], axis=-1).mean())]))
                continue
            ps = np.concatenate(ps)
            out[(sj, a)] = kmeans_dev(ps, REF[sj], K)
    return out


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train, val, test = T.split_file_level(recs, seed=42)
    rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
    tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))

    D = np.load(osp.join(RES, 'setting1_v9_val_probs.npz'), allow_pickle=True)
    f, e, s, y, core = D['f'], D['e'], D['s'], D['y'], D['core']
    sel5 = (e % 5 == 4)
    Yv = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])]).astype('float32')
    Mv = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel5], e[sel5])])
    Sv = s[sel5]; yv = y[sel5]

    # A 组回归预测 (val, sel5 对齐)
    A = np.load(osp.join(RES, 'preds_val_A_group.npz'), allow_pickle=True)
    idx = {(str(ss), int(fr)): i for i, (ss, fr) in enumerate(zip(A['src'], A['frame']))}
    ii = np.array([idx[(str(fi), int(ei))] for fi, ei in zip(f[sel5], e[sel5])])
    P_A = A['pred'][ii]

    # v6 pa 平滑 (全窗口)
    pa_s = {}
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        pa_s[sj] = V3.smooth_all(D['pa_%d' % sj].astype('float64'), f[mk], e[mk], 21)

    for K in (1, 2, 3, 4):
        sub = build_sub(train, REF, K, tpl_val)
        # 1) oracle: 真值动作 + 真值 core + 选离真值最近的子模板
        P_or = np.zeros((len(Yv), 15, 2), dtype='float32')
        # 2) oracle 动作 + 真值 core + 回归选子模板
        P_rn = np.zeros_like(P_or)
        P_rd = np.zeros_like(P_or)
        # 3) 预测门控 (v6 pa>0.7) + 预测动作 (文件级 p12) + 回归选子模板
        z9 = np.load(osp.join(RES, 'setting1_v9_p12dec_preds.npz'), allow_pickle=True)
        P_real = np.zeros_like(P_or)
        for j, gi in enumerate(np.flatnonzero(sel5)):
            sj = int(s[gi]); ff, ee = f[gi], e[gi]
            a = str(y[gi])
            act_ok = bool(core[gi]) if a != 'stand' else False
            if (sj, a) not in sub:
                continue
            cents, mdevs = sub[(sj, a)]
            if act_ok:
                # oracle 选
                dd = ((Yv[j][None] - cents) ** 2).sum((-1, -2))
                P_or[j] = cents[int(dd.argmin())]
                # 回归最近
                dr = ((P_A[j][None] - cents) ** 2).sum((-1, -2))
                P_rn[j] = cents[int(dr.argmin())]
                # 回归偏离量匹配
                dA = float(np.linalg.norm(P_A[j] - REF[sj], axis=-1).mean())
                P_rd[j] = cents[int(np.abs(mdevs - dA).argmin())]
            else:
                rp = rest_val.get((sj, a), rest_val.get((sj, 'stand'), REF[sj]))
                P_or[j] = rp; P_rn[j] = rp; P_rd[j] = rp
            # 真实配置: 文件级预测动作 + v6 门控
            pa_v = pa_s[sj][np.flatnonzero((f[ps_mk(s, sj)] == ff) & (e[ps_mk(s, sj)] == ee))[0]]
            act_p = str(z9['file_pred_val'][j])
            if pa_v > 0.7 and (sj, act_p) in sub:
                cents_p, mdevs_p = sub[(sj, act_p)]
                dr = ((P_A[j][None] - cents_p) ** 2).sum((-1, -2))
                P_real[j] = cents_p[int(dr.argmin())]
            else:
                P_real[j] = rest_val.get((sj, act_p), rest_val.get((sj, 'stand'), REF[sj]))

        r_or = M.eval_combined(P_or, Yv, Mv, Sv, REF)
        r_rn = M.eval_combined(P_rn, Yv, Mv, Sv, REF)
        r_rd = M.eval_combined(P_rd, Yv, Mv, Sv, REF)
        r_re = M.eval_combined(P_real, Yv, Mv, Sv, REF)
        print('K=%d | oracle选 PCK %.4f E1 %.3f E3 %.3f | reg_nn PCK %.4f E1 %.3f E3 %.3f | reg_dev PCK %.4f E1 %.3f E3 %.3f | 真实门控 PCK %.4f E1 %.3f E3 %.3f' % (
            K, r_or['pck'], r_or['e1'], r_or['e3'],
            r_rn['pck'], r_rn['e1'], r_rn['e3'],
            r_rd['pck'], r_rd['e1'], r_rd['e3'],
            r_re['pck'], r_re['e1'], r_re['e3']), flush=True)


def ps_mk(s, sj):
    return np.flatnonzero(s == sj)


if __name__ == '__main__':
    main()
