"""同人动作分类 + "分类→动作模板" 上限检查。

为什么做这个:
    回归模型的输出塌缩到 1 维 (站姿 <-> 一个平均动作姿态), 因为输入分不清动作时
    L2 最优解就是条件均值。换一种输出形式: 先分类 (选方向), 再输出该类别的姿态模板,
    就不会塌缩。
    要判断这条路值不值得走, 先回答两个问题:
      Q1 同一个人、同样 192 维 CSI, 12 类动作能分多准? (之前只测过跨人 0.176)
      Q2 若分类 100% 对, 用"该动作的平均姿态模板"当输出, 能到多少 PCK / E1?
用法: python exp_same_person_cls.py
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
OUT = r'D:\WiFi-CSI\results\same_person_cls.log'


def features(recs, stride=5):
    """窗口特征 576 维: amp 均值/std + 帧间差分均值。"""
    X, y, f = [], [], []
    for r in recs:
        csi = np.abs(r['csi'])
        n = len(csi)
        for st in range(0, n - 20 + 1, stride):
            seg = csi[st:st + 20]
            X.append(np.concatenate([seg.mean(0), seg.std(0),
                                     np.abs(np.diff(seg, axis=0)).mean(0)]).astype('float32'))
            y.append(r['action'])
            f.append(r['file'])
    return np.stack(X), np.array(y), np.array(f)


def fit_mlp(Xtr, ytr, n_cls, seed=0, epochs=60):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    clf = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, n_cls))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr).long()
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    return clf


def main():
    recs = T.load_records(NEW)
    ref = T.standing_ref_poses(recs)
    lines = []

    def log(s):
        print(s); lines.append(s)

    for subj in (1, 2, 3):
        r_s = [r for r in recs if r['subject'] == subj]
        X, y, f = features(r_s)
        acts = sorted(set(y.tolist()))
        a2i = {a: i for i, a in enumerate(acts)}
        yi = np.array([a2i[a] for a in y])
        # leave-one-file-out (36 文件)
        files = sorted(set(f.tolist()))
        correct = 0; tot = 0
        correct_bin = 0
        pred_label = np.zeros(len(yi), dtype=int)
        for fh in files:
            te = (f == fh); tr = ~te
            mu = X[tr].mean(0); sd = np.maximum(X[tr].std(0), 1e-6)
            clf = fit_mlp((X[tr] - mu) / sd, yi[tr], len(acts), seed=0, epochs=30)
            with torch.no_grad():
                p = clf(torch.from_numpy((X[te] - mu) / sd)).argmax(1).numpy()
            pred_label[te] = p
            correct += int((p == yi[te]).sum()); tot += int(te.sum())
            correct_bin += int(((p == a2i['stand']) == (yi[te] == a2i['stand'])).sum())
        acc = correct / tot
        bacc = correct_bin / tot
        log('受试者%d 同人 12 类分类 (留一文件): acc %.3f | 站立 vs 动作 二分类 acc %.3f (n=%d 窗)'
            % (subj, acc, bacc, tot))

        # 端到端: 预测类别 -> 模板 (模板只用其它文件, 留一文件)
        r_map = {r['file']: r for r in r_s}
        tpl_cache = {}
        P, Yt, Mt = [], [], []
        for fh in files:
            tgt = r_map[fh]
            sel = np.flatnonzero(f == fh)
            for k_, ii in enumerate(sel):
                a_pred = acts[pred_label[ii]]
                key = (a_pred, fh)
                if key not in tpl_cache:
                    same = [r for r in r_s if r['action'] == a_pred and r['file'] != fh]
                    tpl_cache[key] = (np.stack([rr['kps'].mean(0) for rr in same], 0).mean(0)
                                      if same else ref[subj])
                e = 19 + 5 * k_
                P.append(tpl_cache[key]); Yt.append(tgt['kps'][e]); Mt.append(tgt['label_mask'][e])
        P = np.stack(P); Yt = np.stack(Yt); Mt = np.stack(Mt)
        m2 = T.metric_summary(P, Yt, Mt)
        pa2, pok2 = T.joint_angles(P, Mt); ta2, tok2 = T.joint_angles(Yt, Mt)
        ae2, _ = T.angle_error(pa2, pok2, ta2, tok2)
        ref_sub = ref[subj]
        dP2 = P - ref_sub; dT2 = Yt - ref_sub
        n_p2 = np.linalg.norm(dP2, axis=-1); n_t2 = np.linalg.norm(dT2, axis=-1)
        act_j2 = (n_t2 > 0.2 * 0.218) & Mt
        e1_2 = float(n_p2[act_j2].mean() / max(n_t2[act_j2].mean(), 1e-12)) if act_j2.any() else float('nan')
        log('  受试者%d 端到端(预测类别→模板): PCK@20 %.4f  MPJPE %.4f  角误差 %.2f°  E1 %.2f'
            % (subj, m2['pck20'], m2['mpjpe'], ae2, e1_2))

    # Q2: "分类→模板"上限: 用同受试者其余文件该动作的平均真值姿态当输出
    log('')
    log('"分类→动作模板" 上限 (留一文件: 输出=同受试者其余文件的该动作平均真值姿态)')
    for subj in (1, 2, 3):
        r_s = [r for r in recs if r['subject'] == subj]
        files = sorted(set(r['file'] for r in r_s))
        preds, ys, masks, acts = [], [], [], []
        for fh in files:
            tgt = [r for r in r_s if r['file'] == fh][0]
            same_act = [r for r in r_s if r['action'] == tgt['action'] and r['file'] != fh]
            tmpl = (np.stack([rr['kps'].mean(0) for rr in same_act], 0).mean(0)
                    if same_act else None)
            if tmpl is None:
                continue
            for e in range(19, len(tgt['ts']), 5):
                preds.append(tmpl); ys.append(tgt['kps'][e]); masks.append(tgt['label_mask'][e])
                acts.append(tgt['action'])
        preds = np.stack(preds); ys = np.stack(ys); masks = np.stack(masks); acts = np.array(acts)
        m = T.metric_summary(preds, ys, masks)
        pa, pok = T.joint_angles(preds, masks)
        ta, tok = T.joint_angles(ys, masks)
        ae, _ = T.angle_error(pa, pok, ta, tok)
        # 自校准 E1: 原点 = 模板的 stand 模板
        sm = [r for r in r_s if r['action'] == 'stand']
        ref_sub = ref[subj]
        dP = preds - ref_sub; dT = ys - ref_sub
        n_p = np.linalg.norm(dP, axis=-1); n_t = np.linalg.norm(dT, axis=-1)
        act_j = (n_t > 0.2 * 0.218) & masks
        e1 = float(n_p[act_j].mean() / max(n_t[act_j].mean(), 1e-12)) if act_j.any() else float('nan')
        log('  受试者%d: PCK@20 %.4f  MPJPE %.4f  角误差 %.2f°  E1(模板/真值) %.2f'
            % (subj, m['pck20'], m['mpjpe'], ae, e1))
        # 对比: 该受试者真值本身的上限 (E1 应=1)
        e1_self = float(n_t[act_j].mean() / max(n_t[act_j].mean(), 1e-12))
        # 也对比目前回归模型在受试者1 的结果 (已知: PCK 0.8885 / 角 11.39 / E1 0.388)
    log('')
    log('对照: 回归模型 new_dual_ampdiff — 受试者3 PCK 0.7960 / 角 19.45° / E1 0.223 ; 受试者1 PCK 0.8885 / 角 11.39° / E1 0.388')

    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n-> %s' % OUT)


if __name__ == '__main__':
    main()
