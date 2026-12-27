"""Setting 1（官方随机文件 70/15/15）下的同人「活跃检测 + 动作分类 → 姿态模板」优化实验。

协议:
    T.split_file_level(records, seed=42) -> train 75 / val 16 / test 17 文件（与回归 A 组同一测试集，653 窗）
    阶段 1: 每受试者用 train 文件训练分类器，val 文件选配置（平滑窗口/阈值/Viterbi）
    阶段 2: 用 train+val 文件重训最终模型，test 文件评估（受试者 1/2/3 合并 653 窗）
    对照: 回归 A 组 (PCK 0.8080 / MPJPE 0.0300 / 活跃角误差 24.54° / E1 0.570) 与 mean-pose 基线 (0.8320 / 0.0301 / 34.23°)

方法:
    1) 同人个体化: 每个受试者单独训练分类器（只用同受试者的训练文件）
    2) 分层: 活跃(动/静)二分类 -> 11 类动作分类（不含 stand）；静 -> stand 模板
    3) 概率时间平滑（滑窗均值） / Viterbi 解码
    4) 模板: 同受试者、同动作、训练文件里活跃帧的姿态均值（stand 用 stand 均值）
用法: python exp_setting1_template.py
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
OUT = r'D:\WiFi-CSI\results\setting1_template.log'
THR = 0.2 * 0.218
REF = None
ACT_MODE = 'mean'


def joint_dev(kps, ref):
    """(T,15,2) -> (T,) 关节偏离程度: mean=全关节均值, max=最大关节."""
    d = np.linalg.norm(kps - ref, axis=-1)
    return d.max(1)


def active_flag(kps, ref):
    if ACT_MODE == 'mean':
        return np.linalg.norm(kps - ref, axis=-1).mean(1) > THR
    return joint_dev(kps, ref) > THR


# ---------------------------------------------------------------- features
def build_features(recs, refs, stride=1):
    X, y, f, e_idx, subj, actv = [], [], [], [], [], []
    for r in recs:
        csi = np.abs(r['csi'])
        n = len(csi)
        af = active_flag(r['kps'], refs[r['subject']])
        for st in range(0, n - 20 + 1, stride):
            seg = csi[st:st + 20]
            X.append(np.concatenate([seg.mean(0), seg.std(0),
                                     np.abs(np.diff(seg, axis=0)).mean(0)]).astype('float32'))
            y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
            subj.append(r['subject']); actv.append(bool(af[st + 19]))
    return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
            np.array(subj), np.array(actv))


def fit_mlp(Xtr, ytr, n_cls, seed=0, epochs=40):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    clf = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, n_cls))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()
    n = len(Xt)
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(clf(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def predict_prob(clf, X):
    with torch.no_grad():
        return torch.softmax(clf(torch.from_numpy(X)), 1).numpy()


def smooth_file_probs(prob, e_idx, k):
    """同一文件内按帧排序的居中滑窗平均（k 帧，k<=1 不平滑）."""
    if k <= 1:
        return prob
    order = np.argsort(e_idx)
    p = prob[order]
    n = len(p)
    half = k // 2
    cs = np.concatenate([np.zeros((1, p.shape[1]), p.dtype), np.cumsum(p, 0)], 0)
    out = np.empty_like(p)
    for i in range(n):
        lo = max(0, i - half); hi = min(n, i + half + 1)
        out[i] = (cs[hi] - cs[lo]) / (hi - lo)
    res = np.empty_like(prob)
    res[order] = out
    return res


def smooth_file_all(prob, f, e, k):
    out = prob.copy()
    for fh in np.unique(f):
        idx = np.flatnonzero(f == fh)
        out[idx] = smooth_file_probs(prob[idx], e[idx], k)
    return out


# ---------------------------------------------------------------- metrics
def eval_combined(P, Y, M, subject, refs):
    m = T.metric_summary(P, Y, M)
    pa, pok = T.joint_angles(P, M); ta, tok = T.joint_angles(Y, M)
    ae_all, _ = T.angle_error(pa, pok, ta, tok)
    ref_stack = np.stack([refs[int(s)] for s in subject], 0)
    sa, sok = T.joint_angles(ref_stack, np.ones_like(M))
    dang = np.abs((ta - sa + 180.0) % 360.0 - 180.0)
    ang_active = (dang > 5.0) & tok & sok
    ae_act, _ = T.angle_error(pa, pok, ta, tok, extra_mask=ang_active)
    dP = P - ref_stack; dT = Y - ref_stack
    nP = np.linalg.norm(dP, axis=-1); nT = np.linalg.norm(dT, axis=-1)
    aj = (nT > THR) & M
    e1 = float(nP[aj].mean() / max(nT[aj].mean(), 1e-12)) if aj.any() else float('nan')
    # E3 活跃关节 PCK
    dist = np.linalg.norm(P - Y, axis=-1)
    scale = np.linalg.norm(Y[:, 2] - Y[:, 12], axis=-1)
    eligible = M[:, 2] & M[:, 12] & (scale > .05)
    hit = (dist <= 0.2 * scale[:, None]) & M & eligible[:, None]
    e3 = float(hit[aj].mean()) if aj.any() else float('nan')
    return dict(pck=m['pck20'], mpjpe=m['mpjpe'], ang=ae_act, ang_all=ae_all,
                e1=e1, e3=e3, n=int(len(P)))


# ---------------------------------------------------------------- model fit
def train_and_predict(tr_recs, subj, FEAT, REF):
    """在该受试者的 tr_recs 上训练 12 类 / 活跃 / 11 类，返回预测（所有窗口）."""
    X, y, f, e, s, actv = FEAT
    sel = (s == subj)
    Xs, ys, fs, es = X[sel], y[sel], f[sel], e[sel]
    asv = actv[sel]
    acts = sorted(set(y.tolist()))
    a2i = {a: i for i, a in enumerate(acts)}
    yi = np.array([a2i[a] for a in ys])
    mu = Xs.mean(0); sd = np.maximum(Xs.std(0), 1e-6)
    Xn = (Xs - mu) / sd
    clf12 = fit_mlp(Xn, yi, len(acts))
    clfa = fit_mlp(Xn, asv.astype(int), 2)
    acts11 = [a for a in acts if a != 'stand']
    a2i11 = {a: i for i, a in enumerate(acts11)}
    m11 = np.array([a in a2i11 for a in ys])
    y11 = np.array([a2i11[a] for a in ys[m11]])
    clf11 = fit_mlp(Xn[m11], y11, len(acts11))
    # 模板（用 tr_recs 中该受试者的文件）
    ref_sub = REF[subj]
    tpl = {}
    for a in acts:
        ks = []
        for r in tr_recs:
            if r['subject'] != subj or r['action'] != a:
                continue
            s_ = active_flag(r['kps'], ref_sub)
            ks.append(r['kps'][s_].mean(0) if s_.sum() >= 5 else r['kps'].mean(0))
        tpl[a] = np.stack(ks).mean(0) if ks else ref_sub
    return dict(clf12=clf12, clfa=clfa, clf11=clf11, acts=acts, acts11=acts11,
                a2i=a2i, mu=mu, sd=sd, tpl=tpl, ref_sub=ref_sub)


def predict_arrays(model, X, f, e):
    Xn = (X - model['mu']) / model['sd']
    p12 = predict_prob(model['clf12'], Xn)
    pa = predict_prob(model['clfa'], Xn)[:, 1]
    p11 = predict_prob(model['clf11'], Xn)
    return p12, pa, p11


def decode_hier(model, f, e, p12, pa, p11, k_smooth=5, thr=0.5, vit_pen=0.0, soft=False):
    acts, acts11 = model['acts'], model['acts11']
    pa_s = smooth_file_all(pa[:, None], f, e, k_smooth)[:, 0]
    p11_s = smooth_file_all(p11, f, e, k_smooth)
    p12_s = smooth_file_all(p12, f, e, k_smooth)
    cls11 = p11_s.argmax(1)
    if vit_pen > 0:
        # 每个文件内 Viterbi 解码 11 类
        for fh in np.unique(f):
            idx = np.flatnonzero(f == fh)
            ordr = idx[np.argsort(e[idx])]
            prob = p11_s[ordr]
            lp = np.log(np.clip(prob, 1e-12, 1.0))
            n, C = lp.shape
            dp = lp[0].copy(); bp = np.zeros((n, C), dtype=int)
            for t in range(1, n):
                trans = dp[:, None] - vit_pen * (1 - np.eye(C))
                bp[t] = trans.argmax(0)
                dp = trans.max(0) + lp[t]
            path = np.zeros(n, dtype=int); path[-1] = dp.argmax()
            for t in range(n - 1, 0, -1):
                path[t - 1] = bp[t, path[t]]
            cls11[ordr] = path
    active = pa_s > thr
    outP = np.zeros((len(f), 15, 2), dtype='float32')
    pred_act = active.astype(int)
    pred_names = np.empty(len(f), dtype=object)
    for i in range(len(f)):
        a = acts11[cls11[i]] if active[i] else 'stand'
        pred_names[i] = a
        if soft and active[i]:
            # 概率加权模板（软输出）
            P_t = np.zeros((15, 2), dtype='float64')
            for ci, an in enumerate(acts11):
                P_t += p11_s[i, ci] * model['tpl'][an]
            outP[i] = P_t
        else:
            outP[i] = model['tpl'][a]
    return outP, pred_act, cls11, p12_s, pa_s, pred_names


def main():
    global REF, ACT_MODE, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--act-mode', default='mean', choices=['mean', 'max'])
    args = ap.parse_args()
    ACT_MODE = args.act_mode
    if ACT_MODE == 'max':
        OUT = r'D:\WiFi-CSI\results\setting1_template_max.log'
    torch.set_num_threads(8)
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs)
    train, val, test = T.split_file_level(recs, seed=42)
    trva = train + val
    print('files train/val/test = %d/%d/%d' % (len(train), len(val), len(test)))

    lines = []

    def log(s=''):
        print(s); lines.append(s)

    FEAT_all = build_features(recs, REF, stride=1)
    X_all, y_all, f_all, e_all, s_all, actv_all = FEAT_all
    tr_files = set(r['file'] for r in train); va_files = set(r['file'] for r in val)
    te_files = set(r['file'] for r in test); trva_files = tr_files | va_files

    def subset(files):
        m = np.array([f in files for f in f_all])
        return (X_all[m], y_all[m], f_all[m], e_all[m], s_all[m], actv_all[m])

    FEAT_TR = subset(tr_files); FEAT_TRVA = subset(trva_files); FEAT_VA = subset(va_files); FEAT_TE = subset(te_files)
    rmap = {r['file']: r for r in recs}

    # ---------------- 阶段 1: train 训练, val 选配置 ----------------
    log('=== 阶段1: train(75) 训练 / val(16) 选配置 ===')
    models_tr = {}
    for subj in (1, 2, 3):
        models_tr[subj] = train_and_predict(train, subj, FEAT_TR, REF)
    val_res = {}
    configs = []
    for k in (1, 5, 9, 15, 21):
        for thr in (0.4, 0.5, 0.6):
            configs.append(('hier_k%d_thr%.1f' % (k, thr), dict(k_smooth=k, thr=thr, vit_pen=0.0)))
    for pen in (1.0, 2.5, 4.0):
        configs.append(('hier_k5_vit%.1f' % pen, dict(k_smooth=5, thr=0.5, vit_pen=pen)))
    for k in (5, 9, 15, 21):
        for thr in (0.4, 0.5):
            configs.append(('hier_k%d_thr%.1f_soft' % (k, thr),
                            dict(k_smooth=k, thr=thr, vit_pen=0.0, soft=True)))
    for name, cfg in configs:
        Ps, Ys, Ms, Ss, accs, aaccs = [], [], [], [], [], []
        for subj in (1, 2, 3):
            msk = (FEAT_VA[4] == subj)
            if msk.sum() == 0:
                continue
            Xv, yv, fv, ev, sv, av = [a[msk] for a in FEAT_VA]
            p12, pa, p11 = predict_arrays(models_tr[subj], Xv, fv, ev)
            outP, pred_act, cls11, p12s, pas, _ = decode_hier(models_tr[subj], fv, ev, p12, pa, p11, **cfg)
            sel5 = (ev % 5 == 4)
            Ms_ = np.stack([rmap[fv[i]]['label_mask'][ev[i]] for i in range(len(yv))])
            Ys_ = np.stack([rmap[fv[i]]['kps'][ev[i]] for i in range(len(yv))])
            Ps.append(outP[sel5]); Ys.append(Ys_[sel5]); Ms.append(Ms_[sel5]); Ss.append(sv[sel5])
            aaccs.append((pred_act[sel5] == av.astype(int)[sel5]).mean())
        P = np.concatenate(Ps); Y = np.concatenate(Ys); M = np.concatenate(Ms); S = np.concatenate(Ss)
        r = eval_combined(P, Y, M, S, REF)
        r['aacc'] = float(np.mean(aaccs))
        val_res[name] = r
        log('  %-22s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f aacc %.3f' % (
            name, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'], r['aacc']))
    # 选 val PCK 最高（综合看 PCK 与 angA）
    best_name = max(val_res, key=lambda n: val_res[n]['pck'])
    log('val 最优配置: %s' % best_name)
    best_cfg = dict(configs)[best_name]

    # 保存 val 上最优配置的预测（给融合/诊断用）
    vPs, vYs, vMs, vSs, vFs, vEs, vYs_, vPred, vAct = [], [], [], [], [], [], [], [], []
    for subj in (1, 2, 3):
        msk = (FEAT_VA[4] == subj)
        if msk.sum() == 0:
            continue
        Xv, yv, fv, ev, sv, av = [a[msk] for a in FEAT_VA]
        p12, pa, p11 = predict_arrays(models_tr[subj], Xv, fv, ev)
        outP, pred_act, cls11, p12s, pas, pred_names = decode_hier(
            models_tr[subj], fv, ev, p12, pa, p11, **best_cfg)
        sel5 = (ev % 5 == 4)
        vMs.append(np.stack([rmap[fv[i]]['label_mask'][ev[i]] for i in range(len(yv))])[sel5])
        vYs.append(np.stack([rmap[fv[i]]['kps'][ev[i]] for i in range(len(yv))])[sel5])
        vPs.append(outP[sel5]); vSs.append(sv[sel5]); vFs.append(fv[sel5]); vEs.append(ev[sel5])
        vYs_.append(yv[sel5]); vPred.append(pred_names[sel5]); vAct.append(pred_act[sel5])
    np.savez_compressed(r'D:\WiFi-CSI\results\setting1_template_val_%s.npz' % ACT_MODE,
                        P=np.concatenate(vPs).astype('float32'),
                        Y=np.concatenate(vYs).astype('float32'),
                        M=np.concatenate(vMs), S=np.concatenate(vSs),
                        f=np.concatenate(vFs), e=np.concatenate(vEs),
                        y=np.concatenate(vYs_), pred=np.concatenate(vPred),
                        active=np.concatenate(vAct), cfg=best_name)

    # ---------------- 阶段 2: train+val 重训, test(17, 653 窗) 评估 ----------------
    log('')
    log('=== 阶段2: train+val(91) 重训 / test(17 文件, 653 窗) ===')
    models_full = {}
    for subj in (1, 2, 3):
        models_full[subj] = train_and_predict(trva, subj, FEAT_TRVA, REF)
    test_res = {}
    test_cache = {}
    oracle = dict(Ps=[], Ys=[], Ms=[], Ss=[])
    for name, cfg in configs:
        Ps, Ys, Ms, Ss, aaccs, accs = [], [], [], [], [], []
        for subj in (1, 2, 3):
            msk = (FEAT_TE[4] == subj)
            if msk.sum() == 0:
                continue
            Xv, yv, fv, ev, sv, av = [a[msk] for a in FEAT_TE]
            p12, pa, p11 = predict_arrays(models_full[subj], Xv, fv, ev)
            outP, pred_act, cls11, p12s, pas, pred_names = decode_hier(
                models_full[subj], fv, ev, p12, pa, p11, **cfg)
            sel5 = (ev % 5 == 4)
            Ms_ = np.stack([rmap[fv[i]]['label_mask'][ev[i]] for i in range(len(yv))])
            Ys_ = np.stack([rmap[fv[i]]['kps'][ev[i]] for i in range(len(yv))])
            Ps.append(outP[sel5]); Ys.append(Ys_[sel5]); Ms.append(Ms_[sel5]); Ss.append(sv[sel5])
            aaccs.append((pred_act[sel5] == av.astype(int)[sel5]).mean())
            accs.append(float((pred_names[sel5] == yv[sel5]).mean()))
            if name == best_name:
                # oracle 模板（真值活跃 -> 真值动作模板, 否则 stand 模板）
                tpl = models_full[subj]['tpl']
                oP = np.stack([tpl[a] if bool(ac) else tpl['stand']
                               for a, ac in zip(yv, av)]).astype('float32')
                oracle['Ps'].append(oP[sel5]); oracle['Ys'].append(Ys_[sel5])
                oracle['Ms'].append(Ms_[sel5]); oracle['Ss'].append(sv[sel5])
                test_cache.setdefault('extra', []).append(dict(
                    f=fv[sel5], e=ev[sel5], y=yv[sel5], pred=pred_names[sel5],
                    active=pred_act[sel5], subj=sv[sel5]))
        P = np.concatenate(Ps); Y = np.concatenate(Ys); M = np.concatenate(Ms); S = np.concatenate(Ss)
        r = eval_combined(P, Y, M, S, REF)
        r['aacc'] = float(np.mean(aaccs)); r['acc'] = float(np.mean(accs))
        test_res[name] = r
        log('  %-22s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f acc %.3f aacc %.3f' % (
            name, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'], r['acc'], r['aacc']))
        if name == best_name:
            test_cache.update(P=P, Y=Y, M=M, S=S)

    r = test_res[best_name]
    log('')
    log('*** 最终 (按 val 选出的 %s): PCK %.4f  MPJPE %.4f  活跃角误差 %.2f°  全部角误差 %.2f°  E1 %.3f  E3 %.3f  acc %.3f ***' % (
        best_name, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'], r['acc']))
    log('对照 A 组回归 (file 同口径): PCK 0.8080  MPJPE 0.0300  活跃角误差 24.54°  全部角误差 13.93°  E1 0.570')
    log('对照 mean-pose 基线:      PCK 0.8320  MPJPE 0.0301  活跃角误差 34.23°  全部角误差 11.39°  E1 0.000')
    if oracle['Ps']:
        oP = np.concatenate(oracle['Ps']); oY = np.concatenate(oracle['Ys'])
        oM = np.concatenate(oracle['Ms']); oS = np.concatenate(oracle['Ss'])
        ro = eval_combined(oP, oY, oM, oS, REF)
        log('模板上界 (真值动作->模板): PCK %.4f  MPJPE %.4f  活跃角误差 %.2f°  全部角误差 %.2f°  E1 %.3f  E3 %.3f' % (
            ro['pck'], ro['mpjpe'], ro['ang'], ro['ang_all'], ro['e1'], ro['e3']))

    # 逐受试者（最优配置）
    log('')
    for subj in (1, 2, 3):
        m = (test_cache['S'] == subj)
        r_ = eval_combined(test_cache['P'][m], test_cache['Y'][m], test_cache['M'][m],
                           test_cache['S'][m], REF)
        log('  受试者%d: n=%d PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f' % (
            subj, r_['n'], r_['pck'], r_['mpjpe'], r_['ang'], r_['ang_all'], r_['e1']))

    extra_all = []
    for ex in test_cache.get('extra', []):
        extra_all.append(ex)
    if extra_all:
        log('')
        log('逐文件 (最优配置):')
        f_cat = np.concatenate([e['f'] for e in extra_all])
        e_cat = np.concatenate([e['e'] for e in extra_all])
        y_cat = np.concatenate([e['y'] for e in extra_all])
        p_cat = np.concatenate([e['pred'] for e in extra_all])
        ac_cat = np.concatenate([e['active'] for e in extra_all])
        for fh in sorted(set(f_cat.tolist())):
            m = f_cat == fh
            r_ = eval_combined(test_cache['P'][m], test_cache['Y'][m], test_cache['M'][m],
                               test_cache['S'][m], REF)
            log('  %-28s n=%3d PCK %.3f angA %5.2f E1 %.3f | 真值%-14s 预测主类=%-14s 活跃%.2f' % (
                fh, int(m.sum()), r_['pck'], r_['ang'], r_['e1'],
                str(sorted(set(y_cat[m].tolist()))),
                max(set(p_cat[m].tolist()), key=lambda z: (p_cat[m] == z).sum()),
                float(ac_cat[m].mean())))
    else:
        f_cat = e_cat = y_cat = p_cat = ac_cat = None

    np.savez_compressed(r'D:\WiFi-CSI\results\setting1_template_preds_%s.npz' % ACT_MODE,
                        P=test_cache['P'].astype('float32'), Y=test_cache['Y'].astype('float32'),
                        M=test_cache['M'], S=test_cache['S'], cfg=best_name,
                        f=f_cat, e=e_cat, y=y_cat, pred=p_cat, active=ac_cat)
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('->', OUT)


if __name__ == '__main__':
    main()
