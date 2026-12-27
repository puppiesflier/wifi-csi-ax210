"""在今晚新录制 7 文件上测试 "开头站立段" 无标签校准 (v9 模板路线).

思路: 新 session 特征偏移主要集中在 base20 的 mean 块 (窗口幅度均值, 静态信道指纹),
      |z| 2~4σ; std / absdiff 块偏移小. 每个 test 文件开头都有 6s+ 站立段,
      用该段 base20 均值把 mean 块对齐回训练站立的均值 (无标签, 不用相机真值/动作标签),
      再看分类时间轴 / 活跃门控 / PCK 是否恢复.

模式:
  none                 原样 (与 exp_test_session_v9.py 基线一致)
  offset_mean6         用开头 6s 站立均值, 只对齐 mean 块 (前 192 维)
  offset_all6          用开头 6s 站立均值, 对齐全部 576 维 (mean/std/absdiff)
  offset_mean4         用开头 4s 站立均值, 只对齐 mean 块 (检查站立段长度敏感性)
  offset_mean_session  用同受试者所有新文件的站立段均值一起估计偏移, 只对齐 mean 块
  affine_mean6         开头 6s 对 mean 块做均值+尺度对齐 (尺度比裁剪到 0.5~2.0)
训练与 exp_test_session_v9.py 完全相同 (new_tata train+val 91 文件, 3 seeds, 40 epochs).
"""
import json
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v8 as V8             # noqa: E402
import exp_test_session_reg as R         # noqa: E402
import exp_test_session_v9 as V9S        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
SEEDS = V9S.SEEDS
EPOCHS = V9S.EPOCHS
HID = V9S.HID
DROP = V9S.DROP
K_P12, TAU, K_PA, THR_GATE = V9S.K_P12, V9S.TAU, V9S.K_PA, V9S.THR_GATE
MODES = ['none', 'offset_mean6', 'offset_all6', 'offset_mean4',
         'offset_mean_session', 'affine_mean6']


def stand_rows(frame_counts):
    """前 F 帧站立段 -> base20 的行数 (窗口结束 e=19..F-1)."""
    return max(int(frame_counts) - 19, 1)


def adapt_base(B, mode, st_mean6, st_std6, st_mean4, tr_mean, tr_std):
    if mode == 'none':
        return B
    B2 = B.copy()
    if mode == 'offset_mean6':
        B2[:, :192] = B[:, :192] - st_mean6[:192] + tr_mean[:192]
    elif mode == 'offset_all6':
        B2 = B - st_mean6 + tr_mean
    elif mode == 'offset_mean4':
        B2[:, :192] = B[:, :192] - st_mean4[:192] + tr_mean[:192]
    elif mode in ('offset_mean_session', 'affine_mean6'):
        # 这两个在使用前把 st_mean6 替换成对应统计 (在调用处处理)
        raise RuntimeError('handled in caller')
    else:
        raise ValueError(mode)
    return B2


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    t0 = time.time()
    recs_all = T.load_records(NEW)
    REF = T.standing_ref_poses(recs_all); M.REF = REF
    train, val, test = T.split_file_level(recs_all, seed=42)
    tr = train + val
    classes = sorted(set(r['action'] for r in recs_all))
    c2i = {a: i for i, a in enumerate(classes)}
    print('训练文件 %d, 类别 %d: %s' % (len(tr), len(classes), classes), flush=True)

    # ---------------- 训练 (与 exp_test_session_v9.py 相同) ----------------
    TR = []
    for r in tr:
        b = V9S.base20(r['csi'])
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        es = np.arange(19, len(r['csi']))
        TR.append(dict(subject=r['subject'], action=r['action'], file=r['file'],
                       base=b, v6=V9S.v6_feats(b), core=cm[es].astype(np.float32),
                       y=np.full(len(b), c2i[r['action']])))
    print('训练特征完成 %.1fs' % (time.time() - t0), flush=True)

    models = {}
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        B = np.concatenate([it['base'] for it in rs], 0)
        V6 = np.concatenate([it['v6'] for it in rs], 0)
        y = np.concatenate([it['y'] for it in rs], 0)
        core = np.concatenate([it['core'] for it in rs], 0)
        mu4 = B.mean(0); sd4 = np.maximum(B.std(0), 1e-6)
        Bn = ((B - mu4) / sd4).astype('float32')
        clf_v4 = [V9S.fit_ce(Bn, y, len(classes), np.ones(len(y), dtype='float32'), s_) for s_ in SEEDS]
        ccnt = np.bincount(y, minlength=len(classes)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[y], 1.0)).astype('float32'); swc /= swc.mean()
        clf_v8 = [V9S.fit_ce(Bn, y, len(classes), swc, s_) for s_ in SEEDS]
        mu6 = V6.mean(0); sd6 = np.maximum(V6.std(0), 1e-6)
        V6n = ((V6 - mu6) / sd6).astype('float32')
        clf_pa = [V2.fit_mlp(V6n, core.astype(int), 2, seed=s_, epochs=EPOCHS,
                             hidden=HID, dropout=DROP) for s_ in SEEDS]
        models[sj] = dict(mu4=mu4, sd4=sd4, mu6=mu6, sd6=sd6,
                          v4=clf_v4, v8=clf_v8, pa=clf_pa)
        print('subj%d 训练完成 (win %d, core %.2f) %.1fs' % (
            sj, len(B), float(core.mean()), time.time() - t0), flush=True)
    Xp, yp = [], []
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        mu, sd = models[sj]['mu4'], models[sj]['sd4']
        for it in rs:
            Xp.append(((it['base'] - mu) / sd).astype('float32')); yp.append(it['y'])
    Xp = np.concatenate(Xp, 0); yp = np.concatenate(yp, 0)
    ccnt = np.bincount(yp, minlength=len(classes)).astype('float64')
    swp = (1.0 / np.maximum(ccnt[yp], 1.0)).astype('float32'); swp /= swp.mean()
    clf_pool = [V9S.fit_ce(Xp, yp, len(classes), swp, s_) for s_ in SEEDS]
    print('pooled 训练完成 (win %d) %.1fs' % (len(Xp), time.time() - t0), flush=True)

    # ---------------- 训练站立参考 (base20 空间) ----------------
    tr_stand = {}
    for sj in (1, 2, 3):
        Bs = np.concatenate([it['base'] for it in TR
                             if it['subject'] == sj and it['action'] == 'stand'], 0)
        # 同时按 6s/4s 窗数截断对齐 (训练站立文件全程站立, 不限窗数, 取全部站立窗)
        tr_stand[sj] = (Bs.mean(0).astype('float32'), np.maximum(Bs.std(0), 1e-6).astype('float32'))
        print('subj%d 训练站立窗 %d' % (sj, len(Bs)), flush=True)

    # ---------------- 新文件 base 与站立段统计 ----------------
    new_recs = R.load_new_records()
    NB = {}
    for r in new_recs:
        NB[r['file']] = V9S.base20(r['csi'])
    def stand_stats(fh, sec, rows_only=False):
        B = NB[fh]
        F = int(round(sec * 20))
        nr = min(stand_rows(F), len(B))
        st = B[:nr]
        return st.mean(0).astype('float32'), np.maximum(st.std(0), 1e-6).astype('float32')
    st6 = {r['file']: stand_stats(r['file'], 6.0) for r in new_recs}
    st4 = {r['file']: stand_stats(r['file'], 4.0) for r in new_recs}
    # 同受试者合并站立均值
    sess6 = {}
    for sj in (1, 2, 3):
        ms = [st6[r['file']][0] for r in new_recs if r['subject'] == sj]
        sess6[sj] = np.mean(ms, 0).astype('float32')

    # 模板 / rest
    def load_dict(path):
        z = np.load(path); d = {}
        for k in z.files:
            s_, a_ = k.split(':', 1)
            d[(int(s_), a_)] = z[k].astype('float32')
        return d
    tpl = load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    si = classes.index('stand')

    res = {}
    probs_out = {}
    for r in new_recs:
        fh = r['file']; sj = r['subject']; mm = models[sj]
        B0 = NB[fh]; n = len(r['csi'])
        tr_m, tr_s = tr_stand[sj]
        st_m6, st_s6 = st6[fh]; st_m4, st_s4 = st4[fh]
        Y, Mm = r['kps'], r['label_mask']
        mv = np.arange(n) >= 19
        ref = REF[sj]
        dT = np.linalg.norm(Y - ref, axis=-1)
        aj_f = ((dT > M.THR) & Mm).any(1)          # 帧级: 任一关节偏离站立参考超阈值
        stand_f = (~aj_f) & Mm.any(1)
        res[fh] = {}
        # 打印各模式
        print('\n================ %s (T=%d, subj%d) ================' % (fh, n, sj), flush=True)
        for mode in MODES:
            if mode == 'none':
                B = B0
            elif mode == 'offset_mean_session':
                B = B0.copy()
                B[:, :192] = B0[:, :192] - sess6[sj][:192] + tr_m[:192]
            elif mode == 'affine_mean6':
                sc = np.clip(st_s6[:192] / tr_s[:192], 0.5, 2.0).astype('float32')
                B = B0.copy()
                B[:, :192] = (B0[:, :192] - st_m6[:192]) / sc + tr_m[:192]
            else:
                B = adapt_base(B0, mode, st_m6, st_s6, st_m4, tr_m, tr_s)
            V6 = V9S.v6_feats(B)
            n4 = ((B - mm['mu4']) / mm['sd4']).astype('float32')
            n6 = ((V6 - mm['mu6']) / mm['sd6']).astype('float32')
            p_v4 = V9S.softmax_of(mm['v4'], n4)
            p_v8 = V9S.softmax_of(mm['v8'], n4)
            p_pool = V9S.softmax_of(clf_pool, n4)
            p_v9 = (0.5 * p_v8 + 0.5 * p_pool).astype('float32')
            with torch.no_grad():
                pa6 = np.mean([torch.softmax(c(torch.from_numpy(n6)), 1).numpy()[:, 1]
                               for c in mm['pa']], 0).astype('float32')
            # 时间轴解码 (与 v9 最终配置一致)
            pm = 0.10 * V9S.box_smooth(p_v4, K_P12) + 0.90 * V9S.box_smooth(p_v9, K_P12)
            o = np.argsort(pm, axis=1)[:, ::-1]
            pred = o[:, 0].copy()
            margin = pm[np.arange(len(pm)), o[:, 0]] - pm[np.arange(len(pm)), o[:, 1]]
            pred[(pred == si) | (margin < TAU)] = si
            pas = V9S.box_smooth(pa6.reshape(-1, 1), K_PA).ravel()
            alpha = (pas > THR_GATE).astype('float32')
            Tpl = np.stack([tpl[(sj, a)] for a in classes])
            Rst = np.stack([rest[(sj, a)] for a in classes])
            Pw = alpha[:, None, None] * Tpl[pred] + (1 - alpha)[:, None, None] * Rst[pred]
            fullP = np.zeros((n, 15, 2), dtype='float32')
            fullP[19:] = Pw; fullP[:19] = Pw[0]
            m_ = M.eval_combined(fullP[mv], Y[mv], Mm[mv], np.full(int(mv.sum()), sj), REF)
            # 门控在 GT 站立帧 / GT 活跃帧 的开启率
            a_full = np.zeros(n, dtype='float32'); a_full[19:] = alpha
            p_full = np.full(n, si, dtype=int); p_full[19:] = pred
            gate_act = float(a_full[aj_f & mv].mean()) if (aj_f & mv).any() else float('nan')
            gate_std = float(a_full[stand_f & mv].mean()) if (stand_f & mv).any() else float('nan')
            nonstand = float((p_full[19:] != si).mean())
            # 段
            lab = [classes[i] for i in pred]
            segs = []
            st = 0
            for i in range(1, len(lab) + 1):
                if i == len(lab) or lab[i] != lab[st]:
                    if lab[st] != 'stand':
                        segs.append('%s[%.1f-%.1fs]' % (lab[st], (st + 19) / 20.0, (i + 18) / 20.0))
                    st = i
            res[fh][mode] = dict(metrics=m_, gate=float(alpha.mean()),
                                 gate_act=gate_act, gate_std=gate_std,
                                 nonstand_frac=nonstand, segs=segs)
            probs_out['%s|%s|p12_v9' % (mode, fh)] = p_v9.astype('float32')
            probs_out['%s|%s|p12_v4' % (mode, fh)] = p_v4.astype('float32')
            probs_out['%s|%s|pa6' % (mode, fh)] = pa6.astype('float32')
            print('  %-20s PCK %.4f MPE %.4f 角A %5.2f E1 %.3f E3 %.3f | 门控 %.0f%% (GT活跃 %.0f%% / GT站立 %.0f%%) | 非站立预测 %.0f%%' % (
                mode, m_['pck'], m_['mpjpe'], m_['ang'], m_['e1'], m_['e3'],
                100 * float(alpha.mean()), 100 * gate_act, 100 * gate_std, 100 * nonstand), flush=True)
            if mode in ('none', 'offset_mean6'):
                print('     段: %s' % (' '.join(segs) if segs else '(无)'), flush=True)

    with open(osp.join(RES, 'test_session_v9_standcal_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    np.savez_compressed(osp.join(RES, 'test_session_v9_standcal_probs.npz'), **probs_out)
    print('\n已保存 test_session_v9_standcal_results.json / _probs.npz', flush=True)

    # 汇总各模式均值
    print('\n===== 7 文件均值 =====', flush=True)
    for mode in MODES:
        ms = [res[r['file']][mode] for r in new_recs]
        print('%-20s PCK %.4f E1 %.3f E3 %.3f 门控 %.0f%% (活跃 %.0f%% / 站立 %.0f%%)' % (
            mode, np.mean([x['metrics']['pck'] for x in ms]),
            np.mean([x['metrics']['e1'] for x in ms]),
            np.mean([x['metrics']['e3'] for x in ms]),
            100 * np.mean([x['gate'] for x in ms]),
            100 * np.nanmean([x['gate_act'] for x in ms]),
            100 * np.nanmean([x['gate_std'] for x in ms])), flush=True)


if __name__ == '__main__':
    main()
