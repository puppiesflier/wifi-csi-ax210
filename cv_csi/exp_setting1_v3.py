"""Setting 1 优化 v3: 保存概率 -> 离线解码/融合实验 (文件级动作共识 + 软门控 + 自适应融合).

v2 特征对比结论: 原始 amp 统计 (mean/std/absdiff, 576 维) 最好; 文件内 z 归一化反而掉点。
v3 重点改进解码与融合 (不改特征):
    1) 文件级动作共识: 每个 npz 文件只有一个动作标签 -> 把整份文件的 p11 概率聚合后再定动作
    2) 活跃门控: 平滑 + Viterbi 二状态序列解码 (可选文件级兜底)
    3) 软门控输出: P = (1-pa)*T_stand + pa*sum_c p11[c]*T_c
    4) 与 A 组回归融合: 全局 λ / 逐受试者 λ / 置信度自适应 λ

用法:
    python exp_setting1_v3.py --stage train_val     # train75 -> val 概率
    python exp_setting1_v3.py --stage train_test    # train+val91 -> test 概率
    python exp_setting1_v3.py --stage decode        # val 选解码配置 -> test 评估
    python exp_setting1_v3.py --stage blend         # val 选 λ -> test 融合评估
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
PROB_VAL = osp.join(RES, 'setting1_v3_val_probs.npz')
PROB_TE = osp.join(RES, 'setting1_v3_test_probs.npz')
TPL_VAL = osp.join(RES, 'setting1_v3_tpl_tr.npz')     # 模板来自 train75 (评 val 用)
TPL_TE = osp.join(RES, 'setting1_v3_tpl_trva.npz')    # 模板来自 train+val91 (评 test 用)
A_VAL = osp.join(RES, 'preds_val_A_group.npz')
A_TE = osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz')


def templates_from(recs, REF):
    out = {}
    for subj in (1, 2, 3):
        ref_sub = REF[subj]
        for a in sorted(set(r['action'] for r in recs if r['subject'] == subj)):
            ks = []
            for r in recs:
                if r['subject'] != subj or r['action'] != a:
                    continue
                s_ = M.active_flag(r['kps'], ref_sub)
                ks.append(r['kps'][s_].mean(0) if s_.sum() >= 5 else r['kps'].mean(0))
            out[(subj, a)] = np.stack(ks).mean(0) if ks else ref_sub
    return out


def save_npz_dict(path, d):
    np.savez_compressed(path, **{('%d:%s' % k): v.astype('float32') for k, v in d.items()})


def load_npz_dict(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        s, a = k.split(':', 1)
        out[(int(s), a)] = z[k]
    return out


def train_and_dump(train_recs, eval_recs, tpl_recs, REF, out_prob, out_tpl, seeds=(0, 1, 2)):
    FEAT_TR = V2.build_feats(train_recs, REF, variant='raw', stride=1)
    models = {}
    for subj in (1, 2, 3):
        models[subj] = V2.train_per_subject(train_recs, subj, FEAT_TR, REF, seeds=seeds,
                                            hidden=(256, 64), dropout=0.3, epochs=40)
        print('  trained subj%d (%d seeds)' % (subj, len(seeds)), flush=True)
    # 评估文件特征 (与训练集文件不重叠; 测试阶段为 test 文件)
    FEAT_EV = V2.build_feats(eval_recs, REF, variant='raw', stride=1)
    X, y, f, e, s, actv = FEAT_EV
    # 各受试者类别表不同 -> 按受试者分别保存 (行顺序 = 该受试者窗口在 FEAT_EV 中的出现顺序)
    out = dict(f=f, e=e, y=y, s=s, actv=actv)
    for subj in (1, 2, 3):
        mk = (s == subj)
        if mk.sum() == 0:
            continue
        p12, pa, p11 = V2.predict_model(models[subj], X[mk], s[mk], None)
        out['pa_%d' % subj] = pa.astype('float32')
        out['p11_%d' % subj] = p11.astype('float32')
        out['p12_%d' % subj] = p12.astype('float32')
        out['acts11_%d' % subj] = np.array(models[subj]['acts11'])
    np.savez_compressed(out_prob, **out)
    save_npz_dict(out_tpl, templates_from(tpl_recs, REF))
    print('saved', out_prob, 'n windows', len(f))


def smooth_all(prob, f, e, k):
    if prob.ndim == 1:
        return M.smooth_file_all(prob[:, None], f, e, k)[:, 0]
    return M.smooth_file_all(prob, f, e, k)


def viterbi_bin(p, pen):
    """二状态 Viterbi: log p 作为发射概率, 状态切换代价 pen."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    lp1 = np.log(p); lp0 = np.log(1 - p)
    n = len(p)
    d0 = np.zeros(n); d1 = np.zeros(n); b = np.zeros((n, 2), dtype=int)
    d0[0] = lp0[0] + 0.0; d1[0] = lp1[0] - pen  # 初始偏好静止
    for t in range(1, n):
        # 到状态 0
        c0 = d0[t - 1]; c1 = d1[t - 1] - pen
        if c0 >= c1:
            d0[t] = c0 + lp0[t]; b[t, 0] = 0
        else:
            d0[t] = c1 + lp0[t]; b[t, 0] = 1
        # 到状态 1
        c0 = d0[t - 1] - pen; c1 = d1[t - 1]
        if c1 >= c0:
            d1[t] = c1 + lp1[t]; b[t, 1] = 1
        else:
            d1[t] = c0 + lp1[t]; b[t, 1] = 0
    st = int(d1[-1] > d0[-1])
    path = np.zeros(n, dtype=int); path[-1] = st
    for t in range(n - 1, 0, -1):
        path[t - 1] = b[t, path[t]]
    return path


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def decode_split(d, tpl, rmap, REF, cfg):
    f, e, y, s = d['f'], d['e'], d['y'], d['s']
    n = len(f)
    k = cfg['k']; thr = cfg['thr']; mode = cfg.get('mode', 'per_frame')
    soft = cfg.get('soft', False)
    P = np.zeros((n, 15, 2), dtype='float32')
    names = np.empty(n, dtype=object)
    active = np.zeros(n, dtype=bool)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        pa = d['pa_%d' % sj].astype('float64')
        p11 = d['p11_%d' % sj].astype('float64')
        acts11 = [str(a) for a in d['acts11_%d' % sj]]
        pa_s = smooth_all(pa, fs, es, k)
        p11_s = smooth_all(p11, fs, es, k)
        # ---- 活跃门控 ----
        if cfg.get('vit_pen', 0) > 0:
            act_s = np.zeros(len(mk), dtype=bool)
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                ordr = ii[np.argsort(es[ii])]
                act_s[ordr] = viterbi_bin(pa_s[ordr], cfg['vit_pen']).astype(bool)
        else:
            act_s = pa_s > thr
        # ---- 动作分类 ----
        if mode == 'per_frame':
            cls = p11_s.argmax(1)
        else:
            cls = np.zeros(len(mk), dtype=int)
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                if mode == 'file_active':
                    sel = ii[act_s[ii]]
                    if len(sel) == 0:
                        cls[ii] = -1; continue
                    score = p11_s[sel].sum(0)
                elif mode == 'file_active_log':
                    sel = ii[act_s[ii]]
                    if len(sel) == 0:
                        cls[ii] = -1; continue
                    score = np.log(np.clip(p11_s[sel], 1e-9, 1)).mean(0)
                elif mode == 'file_pa_weight':
                    score = (p11_s[ii] * pa_s[ii, None]).sum(0)
                elif mode == 'file_all':
                    score = np.log(np.clip(p11_s[ii], 1e-9, 1)).mean(0)
                elif mode == 'file_all_sum':
                    score = p11_s[ii].sum(0)
                else:
                    raise ValueError(mode)
                cls[ii] = int(score.argmax())
        # ---- 输出姿态 ----
        P_sub = np.zeros((len(mk), 15, 2), dtype='float32')
        names_sub = np.empty(len(mk), dtype=object)
        for j in range(len(mk)):
            if act_s[j] and cls[j] >= 0:
                if soft is False or soft == 'hard':
                    a = acts11[int(cls[j])]
                    names_sub[j] = a; P_sub[j] = tpl[(sj, a)]
                else:
                    temp = cfg.get('temp', 1.0)
                    w = p11_s[j].copy()
                    if temp != 1.0:
                        w = w ** (1.0 / temp)
                        w = w / max(w.sum(), 1e-12)
                    P_t = sum(w[c] * tpl[(sj, acts11[c])] for c in range(len(acts11)))
                    if soft == 'pa':
                        P_t = pa_s[j] * P_t + (1 - pa_s[j]) * tpl[(sj, 'stand')]
                    P_sub[j] = P_t
                    names_sub[j] = acts11[int(w.argmax())]
            else:
                names_sub[j] = 'stand'; P_sub[j] = tpl[(sj, 'stand')]
        P[mk] = P_sub; names[mk] = names_sub; active[mk] = act_s
    # ---- 评估 (取 e%5==4 的窗口, 与之前口径一致) ----
    sel5 = (e % 5 == 4)
    Ys = np.stack([rmap[ff]['kps'][int(ee)] for ff, ee in zip(f, e)])
    Ms = np.stack([rmap[ff]['label_mask'][int(ee)] for ff, ee in zip(f, e)])
    r = M.eval_combined(P[sel5], Ys[sel5].astype('float32'), Ms[sel5], s[sel5], REF)
    actv = d['actv'].astype(int)
    r['aacc'] = float((active[sel5] == actv[sel5]).mean())
    r['acc'] = float((names[sel5] == y[sel5]).mean())
    return r, P, names, active, sel5, Ys, Ms, f, e, s, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['train_val', 'train_test', 'decode', 'blend'])
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}

    if args.stage == 'train_val':
        train_and_dump(train, val, train, REF, PROB_VAL, TPL_VAL,
                       seeds=tuple(range(args.seeds)))
        return
    if args.stage == 'train_test':
        train_and_dump(train + val, test, train + val, REF, PROB_TE, TPL_TE,
                       seeds=tuple(range(args.seeds)))
        return

    if args.stage == 'decode':
        tpl_val = load_npz_dict(TPL_VAL)
        tpl_te = load_npz_dict(TPL_TE)
        lines = []

        def log(x=''):
            print(x); lines.append(x)

        # 最终方法族: 文件级动作共识 (同一 npz 文件单动作标签, 整份文件聚合 p11 对数概率定动作)
        # + 平滑活跃门控; 配置 (平滑窗 k / 阈值 thr) 在 val 上按 PCK 选
        configs = []
        for k in (1, 5, 9, 15, 21):
            for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
                configs.append(('file_all_k%d_t%.1f' % (k, thr),
                                dict(k=k, thr=thr, mode='file_all', soft='hard')))
        configs.append(('baseline_pf_k21_t0.6',
                        dict(k=21, thr=0.6, mode='per_frame', soft='hard')))
        val_res = {}
        log('=== val 配置扫描 (train75 训练) ===')
        D_val = load_probs(PROB_VAL)
        for nm, cfg in configs:
            r, *_ = decode_split(D_val, tpl_val, rmap, REF, cfg)
            val_res[nm] = r
            log('  %-34s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f acc %.3f aacc %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'],
                r['acc'], r['aacc']))
        best_nm = max(val_res, key=lambda x: val_res[x]['pck'])
        log('val 最优: %s (PCK %.4f)' % (best_nm, val_res[best_nm]['pck']))
        best_cfg = dict(configs)[best_nm]
        # 前 5 名
        top5 = sorted(val_res, key=lambda x: -val_res[x]['pck'])[:5]
        log('val top5: ' + ', '.join('%s %.4f' % (x, val_res[x]['pck']) for x in top5))
        # ---- test ----
        log('')
        log('=== test 评估 (train+val91 训练) ===')
        D_te = load_probs(PROB_TE)
        r_te, P_te, names_te, act_te, sel5_te, Ys_te, Ms_te, f_te, e_te, s_te, y_te = \
            decode_split(D_te, tpl_te, rmap, REF, best_cfg)
        r_tv, P_val, names_val, act_val, sel5_v, Ys_v, Ms_v, f_v, e_v, s_v, y_v = \
            decode_split(D_val, tpl_val, rmap, REF, best_cfg)
        log('best config %s' % best_nm)
        log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f acc %.3f aacc %.3f' % (
            r_te['pck'], r_te['mpjpe'], r_te['ang'], r_te['ang_all'], r_te['e1'], r_te['e3'],
            r_te['acc'], r_te['aacc']))
        log('  对照 上一版模板: PCK 0.8362 MPE 0.0266 angA 24.10 angAll 11.35 E1 0.528 E3 0.420 acc 0.383 aacc 0.783')
        for subj in (1, 2, 3):
            m = s_te[sel5_te] == subj
            rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                                 s_te[sel5_te][m], REF)
            log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
        # 逐动作
        log('  逐动作:')
        for a in sorted(set(y_te[sel5_te].tolist())):
            m = y_te[sel5_te] == a
            rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                                 s_te[sel5_te][m], REF)
            log('    %-22s n=%3d PCK %.3f angA %.1f acc %.2f aacc %.2f' % (
                a, rr['n'], rr['pck'], rr['ang'],
                float((names_te[sel5_te][m] == y_te[sel5_te][m]).mean()),
                float((act_te[sel5_te][m] == D_te['actv'].astype(int)[sel5_te][m]).mean())))
        np.savez_compressed(osp.join(RES, 'setting1_v3_preds.npz'),
                            P_val=P_val[sel5_v], Y_val=Ys_v[sel5_v], M_val=Ms_v[sel5_v],
                            S_val=s_v[sel5_v], f_val=f_v[sel5_v], e_val=e_v[sel5_v],
                            P=P_te[sel5_te], Y=Ys_te[sel5_te], M=Ms_te[sel5_te],
                            S=s_te[sel5_te], f=f_te[sel5_te], e=e_te[sel5_te],
                            cfg=best_nm)
        with open(osp.join(RES, 'setting1_v3_decode.log'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')
        return

    if args.stage == 'blend':
        d = np.load(osp.join(RES, 'setting1_v3_preds.npz'), allow_pickle=True)
        av = np.load(A_VAL, allow_pickle=True)
        at = np.load(A_TE, allow_pickle=True)
        # ---- val 对齐 ----
        amap = {(str(av['src'][i]), int(av['frame'][i])): i for i in range(len(av['src']))}
        idxv = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f_val'], d['e_val'])])
        print('val matched', (idxv >= 0).sum(), '/', len(idxv))
        PA_v = av['pred'][idxv].astype('float32')
        Pv, Yv, Mv, Sv = d['P_val'], d['Y_val'], d['M_val'], d['S_val']
        print('val template: PCK %.4f' % M.eval_combined(Pv, Yv, Mv, Sv, REF)['pck'])
        best = (-1, 0.0)
        for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
            r = M.eval_combined((1 - lam) * Pv + lam * PA_v, Yv, Mv, Sv, REF)
            print('  val λ=%.2f PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                lam, r['pck'], r['mpjpe'], r['ang'], r['e1']))
            if r['pck'] > best[0]:
                best = (r['pck'], lam)
        lam = best[1]
        print('val 选中 λ=%.2f (PCK %.4f)' % (lam, best[0]))
        # 逐受试者 λ (val)
        lam_sub = {}
        for subj in (1, 2, 3):
            m = Sv == subj
            bb = (-1, lam)
            for l2 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]:
                r = M.eval_combined((1 - l2) * Pv[m] + l2 * PA_v[m], Yv[m], Mv[m], Sv[m], REF)
                if r['pck'] > bb[0]:
                    bb = (r['pck'], l2)
            lam_sub[subj] = bb[1]
            print('  val subj%d best λ=%.2f PCK %.4f (λ=%.2f 时 %.4f)' % (
                subj, bb[1], bb[0], lam,
                M.eval_combined((1 - lam) * Pv[m] + lam * PA_v[m], Yv[m], Mv[m], Sv[m], REF)['pck']))
        # ---- test ----
        amap = {(str(at['src'][i]), int(at['frame'][i])): i for i in range(len(at['src']))}
        idxt = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f'], d['e'])])
        print('test matched', (idxt >= 0).sum(), '/', len(idxt))
        PA_t = at['pred'][idxt].astype('float32')
        Pt, Yt, Mt, St = d['P'], d['Y'], d['M'], d['S']
        print('test template: ', {k: round(v, 4) for k, v in M.eval_combined(Pt, Yt, Mt, St, REF).items()})
        Pb = (1 - lam) * Pt + lam * PA_t
        r = M.eval_combined(Pb, Yt, Mt, St, REF)
        print('test blend λ=%.2f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            lam, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
        Pbs = np.zeros_like(Pt)
        for subj in (1, 2, 3):
            m = St == subj
            Pbs[m] = (1 - lam_sub[subj]) * Pt[m] + lam_sub[subj] * PA_t[m]
            rr = M.eval_combined(Pbs[m], Yt[m], Mt[m], St[m], REF)
            print('  subj%d λ=%.2f: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                subj, lam_sub[subj], rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
        rs = M.eval_combined(Pbs, Yt, Mt, St, REF)
        print('test blend per-subj λ: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            rs['pck'], rs['mpjpe'], rs['ang'], rs['ang_all'], rs['e1'], rs['e3']))
        np.savez_compressed(osp.join(RES, 'setting1_v3_blend_preds.npz'),
                            P=Pb.astype('float32'), P_sub=Pbs.astype('float32'),
                            P_tpl=Pt.astype('float32'), Y=Yt, M=Mt, S=St,
                            f=d['f'], e=d['e'], lam=lam,
                            lam_sub=np.array([lam_sub[1], lam_sub[2], lam_sub[3]]))
        return


if __name__ == '__main__':
    main()
