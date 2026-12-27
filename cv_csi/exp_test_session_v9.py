"""步骤3: 在今晚新录制连续 CSI 上跑 Setting 1 分类模板 v9 路线 (时间轴解码).

新 session 无法用 Setting 1 的逐文件概率产物 (模型在 new_tata 上重训):
  训练数据 = new_tata 的 train+val 91 文件 (与 v9 test 阶段一致: 3 seeds, 40 epochs)
    - v4 p12 路径: 每受试者 base20 (576) 无类别权重 12 类 MLP
    - v8 p12 路径: 每受试者 base20 (576) 类别均衡 12 类 MLP
    - v9 pooled p12: 跨受试者 (受试者内标准化) 类别均衡 12 类 MLP
    - v6 活跃头 pa: 每受试者 [base20, base20 - 文件内中位数] (1152) 二分类 (core 标签)
  解码 (长文件时间轴版, 已在 test 长文件上验证: k=81, tau=0.15):
    pm = 0.10*box(v4 p12) + 0.90*box(0.5*v8sub + 0.5*pool), argmax, margin<tau 或 stand -> stand
    alpha = box(pa_v6, k=21) > 0.70 (v6 门控)
    P = alpha * tpl[sj,act] + (1-alpha) * rest[sj,act]
  评估: 有相机真值时算 PCK@20 / MPJPE / 活跃角 / 全部角 / E1 / E3, 并打印动作时间线.
"""
import glob
import json
import os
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

TEST_DIR = r'D:\WiFi-CSI\cv_csi\test'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
SEEDS = (0, 1, 2)
EPOCHS = 40
HID = (256, 64)
DROP = 0.3
K_P12, TAU, K_PA, THR_GATE = 81, 0.15, 21, 0.70


def base20(csi):
    amp = np.abs(np.asarray(csi, dtype='float32'))
    n = len(amp)
    F = []
    for e in range(19, n):
        seg = amp[e - 19:e + 1]
        F.append(np.concatenate([seg.mean(0), seg.std(0),
                                 np.abs(np.diff(seg, axis=0)).mean(0)]))
    return np.stack(F).astype('float32')


def act_feats(base):
    nw, D = base.shape
    med = np.median(base, 0)
    sd = np.maximum(np.median(np.abs(base - med), 0) * 1.4826, 1e-3)
    z = np.clip((base - med) / sd, -10, 10).astype('float32')
    df = (base - med).astype('float32')
    order = np.argsort(base, axis=0)
    rk = np.empty_like(order, dtype='float32')
    rk[order, np.arange(D)[None, :]] = np.arange(nw, dtype='float32')[:, None]
    rank = (rk / max(nw - 1, 1) - 0.5).astype('float32')
    return np.concatenate([base, df, z, rank], 1).astype('float32')


def v6_feats(base):
    med = np.median(base, axis=0)
    return np.concatenate([base, base - med[None]], 1).astype('float32')


def fit_ce(Xn, y, n_cls, sw, seed):
    return V8.fit_ce(Xn, y, n_cls, seed=seed, epochs=EPOCHS, hidden=HID, dropout=DROP, sw=sw)


def fit_bce(Xn, y, sw, seed):
    return V8.fit_bce(Xn, y.astype(int), seed=seed, epochs=EPOCHS, hidden=HID,
                      dropout=DROP, sw=sw)


def softmax_of(clfs, X):
    with torch.no_grad():
        return np.mean([torch.softmax(c(torch.from_numpy(X)), 1).numpy() for c in clfs], 0)


def prob_of(clfs, X):
    with torch.no_grad():
        return np.mean([torch.sigmoid(c(torch.from_numpy(X)).squeeze(1)).numpy() for c in clfs], 0)


def box_smooth(x, k):
    if k <= 1:
        return x
    n = len(x); half = k // 2
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], dtype=np.float64), np.cumsum(x, 0)], 0)
    lo = np.clip(np.arange(n) - half, 0, n); hi = np.clip(np.arange(n) + half + 1, 0, n)
    out = (cs[hi] - cs[lo]) / (hi - lo)[:, None] if x.ndim == 2 else (cs[hi] - cs[lo]) / (hi - lo)
    return out.astype(np.float32)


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

    # ---------------- 训练特征 ----------------
    TR = []
    for r in tr:
        b = base20(r['csi'])
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        es = np.arange(19, len(r['csi']))
        TR.append(dict(subject=r['subject'], action=r['action'], file=r['file'],
                       base=b, v6=v6_feats(b), core=cm[es].astype(np.float32),
                       y=np.full(len(b), c2i[r['action']])))
    print('训练特征完成 %.1fs' % (time.time() - t0), flush=True)

    models = {}
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        B = np.concatenate([it['base'] for it in rs], 0)
        V6 = np.concatenate([it['v6'] for it in rs], 0)
        y = np.concatenate([it['y'] for it in rs], 0)
        core = np.concatenate([it['core'] for it in rs], 0)
        # v4 p12: 无类别权重
        mu4 = B.mean(0); sd4 = np.maximum(B.std(0), 1e-6)
        Bn = ((B - mu4) / sd4).astype('float32')
        clf_v4 = [fit_ce(Bn, y, len(classes), np.ones(len(y), dtype='float32'), s_) for s_ in SEEDS]
        # v8 p12: 类别均衡
        ccnt = np.bincount(y, minlength=len(classes)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[y], 1.0)).astype('float32'); swc /= swc.mean()
        clf_v8 = [fit_ce(Bn, y, len(classes), swc, s_) for s_ in SEEDS]
        # v6 pa: 二分类 (core), 与 v6 脚本一致: 无权重 CE, 3 seeds
        mu6 = V6.mean(0); sd6 = np.maximum(V6.std(0), 1e-6)
        V6n = ((V6 - mu6) / sd6).astype('float32')
        clf_pa = [V2.fit_mlp(V6n, core.astype(int), 2, seed=s_, epochs=EPOCHS,
                             hidden=HID, dropout=DROP) for s_ in SEEDS]
        models[sj] = dict(mu4=mu4, sd4=sd4, mu6=mu6, sd6=sd6,
                          v4=clf_v4, v8=clf_v8, pa=clf_pa, mu_base=(mu4, sd4))
        print('subj%d 训练完成 (win %d, core %.2f) %.1fs' % (
            sj, len(B), float(core.mean()), time.time() - t0), flush=True)
    # pooled p12: 受试者内标准化后合并
    Xp, yp = [], []
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        mu, sd = models[sj]['mu4'], models[sj]['sd4']
        for it in rs:
            Xp.append(((it['base'] - mu) / sd).astype('float32')); yp.append(it['y'])
    Xp = np.concatenate(Xp, 0); yp = np.concatenate(yp, 0)
    ccnt = np.bincount(yp, minlength=len(classes)).astype('float64')
    swp = (1.0 / np.maximum(ccnt[yp], 1.0)).astype('float32'); swp /= swp.mean()
    clf_pool = [fit_ce(Xp, yp, len(classes), swp, s_) for s_ in SEEDS]
    print('pooled 训练完成 (win %d) %.1fs' % (len(Xp), time.time() - t0), flush=True)

    # ---------------- 新数据预测 ----------------
    new_recs = R.load_new_records()
    out = {}
    for r in new_recs:
        sj = r['subject']
        B = base20(r['csi'])
        V6 = v6_feats(B)
        mm = models[sj]
        n4 = ((B - mm['mu4']) / mm['sd4']).astype('float32')
        n6 = ((V6 - mm['mu6']) / mm['sd6']).astype('float32')
        p_v4 = softmax_of(mm['v4'], n4)
        p_v8 = softmax_of(mm['v8'], n4)
        p_pool = softmax_of(clf_pool, n4)
        p_v9 = (0.5 * p_v8 + 0.5 * p_pool).astype('float32')
        with torch.no_grad():
            pa6 = np.mean([torch.softmax(c(torch.from_numpy(n6)), 1).numpy()[:, 1]
                           for c in mm['pa']], 0).astype('float32')
        out['p12_v4_' + r['file']] = p_v4
        out['p12_v9_' + r['file']] = p_v9
        out['p12_pool_' + r['file']] = p_pool
        out['pa_v6_' + r['file']] = pa6
        print('%-7s T=%d  预测完成 %.1fs' % (r['file'], len(B), time.time() - t0), flush=True)
    np.savez_compressed(osp.join(RES, 'test_session_v9_probs.npz'), **out,
                        classes=np.array(classes))
    print('saved test_session_v9_probs.npz', flush=True)

    # ---------------- 时间轴解码 + 评估 ----------------
    def load_dict(path):
        z = np.load(path)
        d = {}
        for k in z.files:
            s_, a_ = k.split(':', 1)
            d[(int(s_), a_)] = z[k].astype('float32')
        return d
    tpl = load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    si = classes.index('stand')

    res = {}
    for r in new_recs:
        fh = r['file']; sj = r['subject']
        p_v4 = out['p12_v4_' + fh]; p_v9 = out['p12_v9_' + fh]
        pa6 = out['pa_v6_' + fh]
        pm = 0.10 * box_smooth(p_v4, K_P12) + 0.90 * box_smooth(p_v9, K_P12)
        o = np.argsort(pm, axis=1)[:, ::-1]
        pred = o[:, 0].copy()
        margin = pm[np.arange(len(pm)), o[:, 0]] - pm[np.arange(len(pm)), o[:, 1]]
        pred[(pred == si) | (margin < TAU)] = si
        pas = box_smooth(pa6.reshape(-1, 1), K_PA).ravel()
        alpha = (pas > THR_GATE).astype('float32')
        Tpl = np.stack([tpl[(sj, a)] for a in classes])
        Rst = np.stack([rest[(sj, a)] for a in classes])
        Pw = alpha[:, None, None] * Tpl[pred] + (1 - alpha)[:, None, None] * Rst[pred]
        n = len(r['csi'])
        fullP = np.zeros((n, 15, 2), dtype='float32')
        fullP[19:] = Pw.astype('float32')
        fullP[:19] = Pw[0]
        Y, Mm = r['kps'], r['label_mask']
        mv = np.arange(n) >= 19
        m_ = M.eval_combined(fullP[mv], Y[mv], Mm[mv], np.full(int(mv.sum()), sj), REF)
        # 动作时间线
        lab = [classes[i] for i in pred]
        segs = []
        st = 0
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
        np.savez_compressed(osp.join(RES, 'test_session_v9_pred_%s.npz' % fh),
                            pred=fullP, alpha=alpha, pred_cls=np.array(lab, dtype=object),
                            p12_v4=p_v4, p12_v9=p_v9, pa_v6=pa6, ts=r['ts'],
                            Y=Y, mask=Mm)

    with open(osp.join(RES, 'test_session_v9_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 test_session_v9_results.json', flush=True)


if __name__ == '__main__':
    main()
