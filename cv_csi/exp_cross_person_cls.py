"""跨人（留一受试者）版「活跃检测 + 动作分类 → 姿态模板」可行性测试。

对照：同人 (留一文件) 版结果见 exp_same_person_cls.py / exp_gated_template.py
     跨人 12 类分类 0.176（早先 1->3 单对）
本脚本: 训练 = 其余 2 个受试者的全部文件, 测试 = 留出的那个受试者全部文件
       (与 LOSO 同口径, 评估三种输出: 活跃检测 / 12类分类 / 门控模板姿态)
用法: python exp_cross_person_cls.py
"""
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402
from exp_same_person_cls import fit_mlp  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
LOG = r'D:\WiFi-CSI\results\cross_person_cls.log'
THR = 0.2 * 0.218


def features(rs, ref, stride=5):
    X, y, f, e_idx, actv, subj = [], [], [], [], [], []
    for r in rs:
        csi = np.abs(r['csi'])
        n = len(csi)
        dev = np.linalg.norm(r['kps'] - ref[r['subject']], axis=-1).mean(1)
        for st in range(0, n - 20 + 1, stride):
            seg = csi[st:st + 20]
            X.append(np.concatenate([seg.mean(0), seg.std(0),
                                     np.abs(np.diff(seg, axis=0)).mean(0)]).astype('float32'))
            y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
            actv.append(dev[st + 19] > THR); subj.append(r['subject'])
    return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
            np.array(actv), np.array(subj))


def main():
    recs = T.load_records(NEW)
    ref = T.standing_ref_poses(recs)
    lines = []

    def log(s):
        print(s); lines.append(s)

    for te_subj in (1, 2, 3):
        rs_tr = [r for r in recs if r['subject'] != te_subj]
        rs_te = [r for r in recs if r['subject'] == te_subj]
        Xtr, ytr, ftr, etr, atr, str_ = features(rs_tr, ref, stride=5)
        Xte, yte, fte, ete, ate, ste = features(rs_te, ref, stride=5)
        acts = sorted(set(ytr.tolist()))
        a2i = {a: i for i, a in enumerate(acts)}
        yi_tr = np.array([a2i[a] for a in ytr])
        yi_te = np.array([a2i[a] for a in yte])

        mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 1e-6)
        Xtrn = (Xtr - mu) / sd; Xten = (Xte - mu) / sd

        # 1) 活跃检测 (真值偏离 > 阈值, 二分类)
        clf_a = fit_mlp(Xtrn, atr.astype(int), 2, seed=0, epochs=30)
        with torch.no_grad():
            pa = torch.softmax(clf_a(torch.from_numpy(Xten)), 1).numpy()[:, 1]
        pred_act = (pa > 0.5).astype(int)
        act_acc = (pred_act == ate).mean()

        # 2) 12 类动作分类
        clf_c = fit_mlp(Xtrn, yi_tr, len(acts), seed=0, epochs=30)
        with torch.no_grad():
            pc = torch.softmax(clf_c(torch.from_numpy(Xten)), 1).numpy()
        pred_cls = pc.argmax(1)
        cls_acc = (pred_cls == yi_te).mean()

        # 3) 模板 (从训练受试者构建, 每人每动作分别算再平均)
        def tpl(a, active):
            ks = []
            for s in set(str_.tolist()):
                rr_s = [r for r in rs_tr if r['subject'] == s and r['action'] == a]
                if not rr_s:
                    continue
                v = []
                for rr in rr_s:
                    if active:
                        dev = np.linalg.norm(rr['kps'] - ref[s], axis=-1).mean(1)
                        sel = dev > THR
                        if sel.sum() >= 5:
                            v.append(rr['kps'][sel].mean(0)); continue
                    v.append(rr['kps'].mean(0))
                ks.append(np.stack(v).mean(0))
            return np.stack(ks).mean(0) if ks else None

        cache = {}
        outP = np.zeros((len(Xte), 15, 2), dtype='float32')
        for i in range(len(Xte)):
            a = acts[pred_cls[i]]
            key = (a, bool(pred_act[i]))
            if key not in cache:
                cache[key] = tpl(a, key[1])
            outP[i] = cache[key] if cache[key] is not None else ref[te_subj]

        # 4) 评估 (相对各自的站立参考 计算 E1; 与回归模型同口径用 ref[te_subj])
        na = int(te_subj)
        Yt, Mt = [], []
        # 用文件+frame 取真值
        rmap = {r['file']: r for r in rs_te}
        for i in range(len(Xte)):
            r = rmap[fte[i]]
            Yt.append(r['kps'][ete[i]]); Mt.append(r['label_mask'][ete[i]])
        Yt = np.stack(Yt); Mt = np.stack(Mt)
        m = T.metric_summary(outP, Yt, Mt)
        p_a, p_ok = T.joint_angles(outP, Mt)
        t_a, t_ok = T.joint_angles(Yt, Mt)
        ae, _ = T.angle_error(p_a, p_ok, t_a, t_ok)
        rref = ref[te_subj]
        nP = np.linalg.norm(outP - rref, axis=-1)
        nT = np.linalg.norm(Yt - rref, axis=-1)
        aj = (nT > THR) & Mt
        e1 = float(nP[aj].mean() / max(nT[aj].mean(), 1e-12))
        log('留出受试者%d: 活跃acc %.3f | 12类acc %.3f | 门控模板 PCK %.4f MPJPE %.4f 角误差 %.2f° E1 %.3f'
            % (na, act_acc, cls_acc, m['pck20'], m['mjpe'] if 'mjpe' in m else m['mpjpe'], ae, e1))

    log('')
    log('对照(同人留一文件, 受试者3): 活跃acc 0.827 | 12类acc 0.498 | PCK 0.805 MPJPE 0.031 角误差 12.95° E1 0.473')
    log('对照(跨人回归 new_dual_ampdiff, 受试者3): PCK 0.796 MPJPE 0.034 角误差 19.45° E1 0.223')

    with open(LOG, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('-> %s' % LOG)


if __name__ == '__main__':
    main()
