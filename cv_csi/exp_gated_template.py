"""同人“活跃检测 + 动作分类 → 姿态模板” 流水线 (留一文件交叉验证)。

动机:
    纯回归模型输出塌缩到 1 维（站姿 <-> 一个平均动作）。同一个人数据里 CSI 能
    分类动作 (12 类 48~70%)，所以改成离散选择:
      - 活跃检测: 这一窗人是否在做动作 (真值偏离站立 > 阈值) -> 二分类
      - 动作分类: 12 类
      - 输出: 活跃 -> 该动作的「活跃帧平均模板」; 不活跃 -> 站立模板
    这样输出会真的"跟动作走", 并且不会塌缩。

输出:
    D:\\WiFi-CSI\\results\\gated_template.log
    D:\\WiFi-CSI\\results\\gated_template_subj3_preds.npz   (给视频用)
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402
from exp_same_person_cls import fit_mlp  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
LOG = r'D:\WiFi-CSI\results\gated_template.log'
NPZ = r'D:\WiFi-CSI\results\gated_template_subj3_preds.npz'
THR = 0.2 * 0.218


def main():
    recs = T.load_records(NEW)
    ref = T.standing_ref_poses(recs)
    lines = []

    def log(s):
        print(s); lines.append(s)

    # ---------- 特征 (stride=1, 保证视频逐帧平滑) ----------
    def build(rs, stride=1):
        X, y, f, e_idx, actv = [], [], [], [], []
        for r in rs:
            csi = np.abs(r['csi'])
            n = len(csi)
            dev = np.linalg.norm(r['kps'] - ref[r['subject']], axis=-1).mean(1)
            for st in range(0, n - 20 + 1, stride):
                seg = csi[st:st + 20]
                X.append(np.concatenate([seg.mean(0), seg.std(0),
                                         np.abs(np.diff(seg, axis=0)).mean(0)]).astype('float32'))
                y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
                actv.append(dev[st + 19] > THR)
        return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
                np.array(actv))

    saved = {}
    for subj in (3,):
        rs = [r for r in recs if r['subject'] == subj]
        X, y, f, e_idx, actv = build(rs, stride=1)
        acts = sorted(set(y.tolist()))
        a2i = {a: i for i, a in enumerate(acts)}
        yi = np.array([a2i[a] for a in y])
        files = sorted(set(f.tolist()))
        rmap = {r['file']: r for r in rs}
        log('受试者%d: %d 窗, %d 文件' % (subj, len(y), len(files)))

        # 模板: 对每个 (action, 留出文件) 算
        tpl_cache = {}

        def tpl(a, fh, active):
            key = (a, fh, active)
            if key in tpl_cache:
                return tpl_cache[key]
            same = [r for r in rs if r['action'] == a and r['file'] != fh]
            ks = []
            for rr in same:
                if active:
                    dev = np.linalg.norm(rr['kps'] - ref[subj], axis=-1).mean(1)
                    sel = dev > THR
                    if sel.sum() >= 5:
                        ks.append(rr['kps'][sel].mean(0)); continue
                ks.append(rr['kps'].mean(0))
            out = np.stack(ks).mean(0) if ks else ref[subj]
            tpl_cache[key] = out
            return out

        pred_act = np.zeros(len(y), dtype=int)     # 预测是否活跃
        pred_cls = np.zeros(len(y), dtype=int)
        act_prob = np.zeros(len(y), dtype='float32')
        cls_prob = np.zeros(len(y), dtype='float32')

        for fh in files:
            te = (f == fh); tr = ~te
            mu = X[tr].mean(0); sd = np.maximum(X[tr].std(0), 1e-6)
            Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
            # 活跃检测二分类
            clf_a = fit_mlp(Xtr, actv[tr].astype(int), 2, seed=0, epochs=30)
            with torch.no_grad():
                pa = torch.softmax(clf_a(torch.from_numpy(Xte)), 1).numpy()[:, 1]
            act_prob[te] = pa; pred_act[te] = (pa > 0.5).astype(int)
            # 12 类动作分类
            clf_c = fit_mlp(Xtr, yi[tr], len(acts), seed=0, epochs=30)
            with torch.no_grad():
                pc = torch.softmax(clf_c(torch.from_numpy(Xte)), 1).numpy()
            cls_prob[te] = pc.max(1); pred_cls[te] = pc.argmax(1)
            print('  [%s] 活跃acc %.3f 类别acc %.3f' % (
                fh, ((pa > 0.5) == actv[te]).mean(), (pc.argmax(1) == yi[te]).mean()))

        # 输出姿态
        outP = np.zeros((len(y), 15, 2), dtype='float32')
        for i in range(len(y)):
            a = acts[pred_cls[i]]
            outP[i] = tpl(a, f[i], active=bool(pred_act[i]))

        # 评估
        Yt, Mt = [], []
        for i in range(len(y)):
            r = rmap[f[i]]
            Yt.append(r['kps'][e_idx[i]]); Mt.append(r['label_mask'][e_idx[i]])
        Yt = np.stack(Yt); Mt = np.stack(Mt)
        m = T.metric_summary(outP, Yt, Mt)
        pa, pok = T.joint_angles(outP, Mt); ta, tok = T.joint_angles(Yt, Mt)
        ae, _ = T.angle_error(pa, pok, ta, tok)
        r3 = ref[subj]
        dP = outP - r3; dT = Yt - r3
        nP = np.linalg.norm(dP, axis=-1); nT = np.linalg.norm(dT, axis=-1)
        aj = (nT > THR) & Mt
        e1 = float(nP[aj].mean() / max(nT[aj].mean(), 1e-12))
        log('活跃检测 acc %.3f (actv 比例 %.2f) | 12类 acc %.3f'
            % ((pred_act == actv).mean(), actv.mean(), (pred_cls == yi).mean()))
        log('门控模板输出: PCK@20 %.4f  MPJPE %.4f  角误差 %.2f°  自校 E1 %.3f'
            % (m['pck20'], m['mpjpe'], ae, e1))

        saved = dict(src=f, frame=e_idx, Y=Yt.astype('float32'),
                     M=Mt, outP=outP.astype('float32'),
                     pred_act=pred_act, pred_cls=pred_cls, acts=np.array(acts),
                     act_prob=act_prob, cls_prob=cls_prob,
                     actv=actv)
    np.savez_compressed(NPZ, **saved)
    with open(LOG, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('-> %s / %s' % (LOG, NPZ))


if __name__ == '__main__':
    main()
