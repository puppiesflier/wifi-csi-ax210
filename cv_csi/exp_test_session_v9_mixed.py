"""B2. v9 分类模板路线在混合数据 (new_tata + tata, 196 文件) 上重训 -> 今晚新 session 时间轴解码.

与 exp_test_session_v9.py 相同流程, 区别: 训练用 new_tata(108) + tata(88) 全部文件 (两场 session).
输出: results/test_session_v9_mixed_probs.npz / test_session_v9_mixed_pred_*.npz / test_session_v9_mixed_results.json
"""
import json
import os.path as osp
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_test_session_reg as R         # noqa: E402
import exp_test_session_v9 as V9S        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
MIXED = r'D:\WiFi-CSI\cv_csi\mixed_data'
RES = r'D:\WiFi-CSI\results'
K_P12, TAU, K_PA, THR_GATE = 81, 0.15, 21, 0.70


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    t0 = time.time()
    ref_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(ref_recs); M.REF = REF
    recs_all = T.load_records(MIXED)
    classes = sorted(set(r['action'] for r in recs_all))
    c2i = {a: i for i, a in enumerate(classes)}
    print('混合训练文件 %d, 类别 %d' % (len(recs_all), len(classes)), flush=True)

    TR = []
    for r in recs_all:
        b = V9S.base20(r['csi'])
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        es = np.arange(19, len(r['csi']))
        TR.append(dict(subject=r['subject'], action=r['action'], file=r['file'],
                       base=b, v6=V9S.v6_feats(b), core=cm[es].astype(np.float32),
                       y=np.full(len(b), c2i[r['action']])))
    print('混合训练特征完成 %.1fs' % (time.time() - t0), flush=True)

    models = {}
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        B = np.concatenate([it['base'] for it in rs], 0)
        V6 = np.concatenate([it['v6'] for it in rs], 0)
        y = np.concatenate([it['y'] for it in rs], 0)
        core = np.concatenate([it['core'] for it in rs], 0)
        mu4 = B.mean(0); sd4 = np.maximum(B.std(0), 1e-6)
        Bn = ((B - mu4) / sd4).astype('float32')
        clf_v4 = [V9S.fit_ce(Bn, y, len(classes), np.ones(len(y), dtype='float32'), s_) for s_ in V9S.SEEDS]
        ccnt = np.bincount(y, minlength=len(classes)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[y], 1.0)).astype('float32'); swc /= swc.mean()
        clf_v8 = [V9S.fit_ce(Bn, y, len(classes), swc, s_) for s_ in V9S.SEEDS]
        mu6 = V6.mean(0); sd6 = np.maximum(V6.std(0), 1e-6)
        V6n = ((V6 - mu6) / sd6).astype('float32')
        clf_pa = [V2.fit_mlp(V6n, core.astype(int), 2, seed=s_, epochs=V9S.EPOCHS,
                             hidden=V9S.HID, dropout=V9S.DROP) for s_ in V9S.SEEDS]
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
    clf_pool = [V9S.fit_ce(Xp, yp, len(classes), swp, s_) for s_ in V9S.SEEDS]
    print('pooled 训练完成 (win %d) %.1fs' % (len(Xp), time.time() - t0), flush=True)

    new_recs = R.load_new_records()
    out = {}
    for r in new_recs:
        sj = r['subject']
        B = V9S.base20(r['csi']); V6 = V9S.v6_feats(B)
        mm = models[sj]
        n4 = ((B - mm['mu4']) / mm['sd4']).astype('float32')
        n6 = ((V6 - mm['mu6']) / mm['sd6']).astype('float32')
        p_v4 = V9S.softmax_of(mm['v4'], n4)
        p_v8 = V9S.softmax_of(mm['v8'], n4)
        p_pool = V9S.softmax_of(clf_pool, n4)
        p_v9 = (0.5 * p_v8 + 0.5 * p_pool).astype('float32')
        with torch.no_grad():
            pa6 = np.mean([torch.softmax(c(torch.from_numpy(n6)), 1).numpy()[:, 1]
                           for c in mm['pa']], 0).astype('float32')
        out['p12_v4_' + r['file']] = p_v4
        out['p12_v9_' + r['file']] = p_v9
        out['p12_pool_' + r['file']] = p_pool
        out['pa_v6_' + r['file']] = pa6
        print('%-7s T=%d 预测完成 %.1fs' % (r['file'], len(B), time.time() - t0), flush=True)
    np.savez_compressed(osp.join(RES, 'test_session_v9_mixed_probs.npz'), **out,
                        classes=np.array(classes))
    print('saved test_session_v9_mixed_probs.npz', flush=True)

    def load_dict(path):
        z = np.load(path); d = {}
        for k in z.files:
            s_, a_ = k.split(':', 1); d[(int(s_), a_)] = z[k].astype('float32')
        return d
    tpl = load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    si = classes.index('stand')

    res = {}
    for r in new_recs:
        fh = r['file']; sj = r['subject']
        p_v4 = out['p12_v4_' + fh]; p_v9 = out['p12_v9_' + fh]; pa6 = out['pa_v6_' + fh]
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
        n = len(r['csi'])
        fullP = np.zeros((n, 15, 2), dtype='float32')
        fullP[19:] = Pw.astype('float32'); fullP[:19] = Pw[0]
        Y, Mm = r['kps'], r['label_mask']
        mv = np.arange(n) >= 19
        m_ = M.eval_combined(fullP[mv], Y[mv], Mm[mv], np.full(int(mv.sum()), sj), REF)
        lab = [classes[i] for i in pred]
        segs = []; st = 0
        for i in range(1, len(lab) + 1):
            if i == len(lab) or lab[i] != lab[st]:
                if lab[st] != 'stand':
                    segs.append('%s[%.1fs-%.1fs]' % (lab[st], (st + 19) / 20.0, (i + 18) / 20.0))
                st = i
        print('\n%-7s PCK %.4f MPE %.4f 角A %5.2f 角All %5.2f E1 %.3f E3 %.3f  门控开启 %.0f%%' % (
            fh, m_['pck'], m_['mpjpe'], m_['ang'], m_['ang_all'], m_['e1'], m_['e3'],
            100 * float(alpha.mean())), flush=True)
        print('   动作段: %s' % (' '.join(segs) if segs else '(无)'), flush=True)
        res[fh] = dict(metrics=m_, gate=float(alpha.mean()), segments=segs)
        np.savez_compressed(osp.join(RES, 'test_session_v9_mixed_pred_%s.npz' % fh),
                            pred=fullP, alpha=alpha, pred_cls=np.array(lab, dtype=object),
                            p12_v4=p_v4, p12_v9=p_v9, pa_v6=pa6, ts=r['ts'], Y=Y, mask=Mm)
    with open(osp.join(RES, 'test_session_v9_mixed_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
    print('\n已保存 test_session_v9_mixed_results.json', flush=True)


if __name__ == '__main__':
    main()
