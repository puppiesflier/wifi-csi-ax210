"""Setting 2 回归路线 (对照): l2o 跨人预训练 (A 组配方) + 自校准 / 少样本微调.

折: 目标受试者 t (l2o fold = t-1, 权重 results/wiflow_ax210_new_e1_l2o_f{t-1}/best_pose_model.pth)
条件:
    R0      纯跨人 (原配方预处理, 复现 metrics.json)
    R1      输入自校准 stand-refit (目标 stand 文件重算 csi_mean/std 与 diff 统计)
    R1all   诊断上界: 目标全部文件重算统计
    R2      输出自校准: 用模型在目标 stand 上的输出当原点 (E1/E3/角误差自校准口径)
    R2b     目标 K 文件上拟合逐关节平移 (offset, scale 固定 1) 校准输出
    R3      少样本微调: 从 l2o 权重出发, 在目标 K 个有标签文件上微调
            (冻结 attention/decoder 与全部 BatchNorm 统计, lr=3e-5, 12 epoch,
             按校准文件 PCK 选最优权重; 训练/评估均用 R0 原预处理)
            R3a=1 stand; R3b=1 stand+lie; R3c=每动作1次(3轮换); R3d=每动作2次(3轮换)
"""
import copy
import json
import os.path as osp
import re
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
CLASSES = sorted(['bend', 'both_lift', 'front_walk', 'left_and_right_walk', 'left_lift',
                  'left_turn', 'lie', 'right_lift', 'right_turn', 'sit', 'squat', 'stand'])


def build_model(prep):
    in_dim = prep['csi_mean'].shape[0]
    diff_dim = prep['prep_diff']['csi_mean'].shape[0]
    return T.DualBranchPoseModel(
        dropout=0.3, residual=True, mean_pose=prep['mean_pose'], in_dim=in_dim,
        diff_dim=diff_dim, with_motion_head=True, arch='native', with_delta_head=False)


def stats_from(recs):
    xa = np.concatenate([T.make_feature(r['csi'], 'ampdiff', 'perlink') for r in recs])
    xd = np.concatenate([T.make_feature(r['csi'], 'diff', 'perlink') for r in recs])
    return dict(csi_mean=xa.mean(0).astype('float32'),
                csi_std=np.maximum(xa.std(0), .01).astype('float32'),
                prep_diff=dict(csi_mean=xd.mean(0).astype('float32'),
                               csi_std=np.maximum(xd.std(0), .01).astype('float32')))


def make_prep(base, recs):
    p = copy.deepcopy(base)
    st = stats_from(recs)
    p['csi_mean'] = st['csi_mean']; p['csi_std'] = st['csi_std']
    p['prep_diff'] = st['prep_diff']
    return p


def eval_recs(model, recs, prep, dual=True):
    ds = T.SeqDataset(recs, prep, dual=dual)
    ds.attach(prep)
    P, Y, M_ = T.predict(model, ds, dual=dual)
    S = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    files = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples], dtype=object)
    return P, Y, M_, S, files


def metric(P, Y, M_, S, refs):
    return M.eval_combined(P, Y, M_, S, refs)


def fit_translation(P, Y, M_):
    """逐关节平移校准: B[j] = mean(Y - P) (scale 固定为 1, 避免 stand 文件退化到常数)."""
    B = np.zeros((15, 2), dtype='float32')
    for j in range(15):
        m = M_[:, j]
        if m.sum() >= 1:
            B[j] = (Y[m, j] - P[m, j]).mean(0)
    return B


def freeze_bn(model):
    """把 BatchNorm 全部切到 eval: 用预训练 running stats, 不被少量校准窗口污染."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def cal_pck(model, recs, prep, ref):
    P, Y, M_, S, _ = eval_recs(model, recs, prep)
    return float(metric(P, Y, M_, S, ref)['pck'])


def finetune(ck_state, prep, cal_recs, ref, epochs=12, lr=3e-5, batch=32):
    torch.manual_seed(0)
    model = build_model(prep)
    model.load_state_dict(ck_state)
    # 冻结 attention/decoder, 训练 encoder/gate/aux
    for n, p in model.named_parameters():
        if '.attention.' in n or '.decoder.' in n:
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    ds = T.SeqDataset(cal_recs, prep, dual=True)
    ds.attach(prep)
    loader = DataLoader(ds, batch_size=min(batch, len(ds)), shuffle=True,
                        generator=torch.Generator().manual_seed(0))
    model.eval()
    init_pck = cal_pck(model, cal_recs, prep, ref)
    best_pck, best_state = init_pck, {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        model.train(); freeze_bn(model)
        for xa, xd, y, m, _ in loader:
            p = model(xa, xd)
            loss = T.masked_loss(p, y, m, beta=0.05) + 0.2 * T.masked_bone_loss(p, y, m, beta=0.05)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        model.eval()
        pc = cal_pck(model, cal_recs, prep, ref)
        if pc > best_pck:
            best_pck = pc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, init_pck, best_pck


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    log = []
    summary = {}

    def lg(x=''):
        print(x, flush=True); log.append(x)

    for t in (1, 2, 3):
        fold = t - 1
        ck_path = osp.join(RES, 'wiflow_ax210_new_e1_l2o_f%d' % fold, 'best_pose_model.pth')
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        prep0 = ck['preprocessing']
        model0 = build_model(prep0)
        model0.load_state_dict(ck['state_dict']); model0.eval()
        tgt = [r for r in recs if r['subject'] == t]
        tgt_files = sorted(set(r['file'] for r in tgt))
        by_rep = {}
        for r in tgt:
            rep = int(re.search(r'(\d)\.npz$', r['file']).group(1))
            by_rep[(r['action'], rep)] = r['file']
        stand_files = sorted([r['file'] for r in tgt if r['action'] == 'stand'])
        lg('\n================ Fold %d (目标受试者 %d) ================' % (t, t))

        # ---- R0 纯跨人 ----
        P0, Y, M_, S, files = eval_recs(model0, tgt, prep0)
        r0 = metric(P0, Y, M_, S, REF)
        lg('R0 纯跨人 (原预处理)        PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
            r0['pck'], r0['mpjpe'], r0['ang'], r0['ang_all'], r0['e1'], r0['e3']))
        # ---- R1 stand-refit ----
        prep1 = make_prep(prep0, [rmap[f] for f in stand_files])
        P1, _, _, _, _ = eval_recs(model0, tgt, prep1)
        r1 = metric(P1, Y, M_, S, REF)
        lg('R1 stand-refit             PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
            r1['pck'], r1['mpjpe'], r1['ang'], r1['ang_all'], r1['e1'], r1['e3']))
        # ---- R1all 诊断上界 ----
        prep_all = make_prep(prep0, tgt)
        Pall, _, _, _, _ = eval_recs(model0, tgt, prep_all)
        rall = metric(Pall, Y, M_, S, REF)
        lg('R1all all-refit (上界)     PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
            rall['pck'], rall['mpjpe'], rall['ang'], rall['ang_all'], rall['e1'], rall['e3']))

        # ---- R2 输出自校准 (模型 stand 输出当原点) ----
        for nm, P, prep in (('R0', P0, prep0), ('R1', P1, prep1)):
            # stand 文件窗口的预测均值当原点
            m_st = np.isin(files, stand_files)
            origin = P[m_st].mean(0)
            refs_self = {t: origin.astype('float32')}
            rs = metric(P, Y, M_, S, refs_self)
            lg('%s 自校准原点 (stand输出)  PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
                nm, rs['pck'], rs['mpjpe'], rs['ang'], rs['ang_all'], rs['e1'], rs['e3']))

        # ---- R2b 输出平移校准 (在 K 文件上拟合 offset, scale=1) ----
        def translation_eval(prep, cal_files, P_all, files_all, tag):
            cal_recs = [rmap[x] for x in cal_files]
            Pc, Yc, Mc, _, _ = eval_recs(model0, cal_recs, prep)
            B = fit_translation(Pc, Yc, Mc)
            P2 = P_all + B[None]
            keep = ~np.isin(files_all, np.array(cal_files, dtype=object))
            S2 = S[keep]
            r = metric(P2[keep], Y[keep], M_[keep], S2, REF)
            rb = metric(P_all[keep], Y[keep], M_[keep], S2, REF)
            lg('%s 平移校准 (%d文件)   PCK %.4f (校准前 %.4f) MPE %.4f angA %5.1f E1 %.3f E3 %.3f' % (
                tag, len(cal_files), r['pck'], rb['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3']))
            return r

        translation_eval(prep0, [stand_files[0]], P0, files, 'R2b 1stand')
        lie_files = sorted([f for f in tgt_files if rmap[f]['action'] == 'lie'])
        translation_eval(prep0, [stand_files[0], lie_files[0]], P0, files, 'R2b 1stand+lie')

        # ---- R3 少样本微调 ----
        def ft_eval(cal_files, eval_files, tag):
            cal_recs = [rmap[x] for x in cal_files]
            model, cal0, cal1 = finetune(ck['state_dict'], prep0, cal_recs, REF,
                                         epochs=12, lr=3e-5)
            ev_recs = [rmap[x] for x in eval_files]
            P, Y2, M2, S2, _ = eval_recs(model, ev_recs, prep0)
            r = metric(P, Y2, M2, S2, REF)
            # 同评估集上的未微调对照 (R0)
            keep = np.isin(files, np.array(eval_files, dtype=object))
            rb = metric(P0[keep], Y[keep], M_[keep], S[keep], REF)
            lg('%s (微调) PCK %.4f (未微调 %.4f) MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f | calPCK %.3f->%.3f' % (
                tag, r['pck'], rb['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'], cal0, cal1))
            return r

        # R3a: 1 stand 文件 (轮换 3 个 stand 文件)
        rs = []
        for sf in stand_files:
            ev = [x for x in tgt_files if x != sf]
            rs.append(ft_eval([sf], ev, 'R3a 1stand(%s)' % sf))
        agg = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
        lg('R3a 1stand 3轮换均值       PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
            agg['pck'], agg['mpjpe'], agg['ang'], agg['ang_all'], agg['e1'], agg['e3']))
        # R3b: 1 stand + lie
        ft_eval([stand_files[0], lie_files[0]],
                [x for x in tgt_files if x not in (stand_files[0], lie_files[0])], 'R3b 1stand+lie')
        # R3c / R3d: 每动作 1 / 2 次
        for K in (1, 2):
            rot = []
            for r_eval in (1, 2, 3):
                if K == 1:
                    cal_reps = [r_eval]; ev_reps = [x for x in (1, 2, 3) if x != r_eval]
                else:
                    cal_reps = [x for x in (1, 2, 3) if x != r_eval]; ev_reps = [r_eval]
                cal = [by_rep[(a, rp)] for a in CLASSES for rp in cal_reps if (a, rp) in by_rep]
                ev = [by_rep[(a, rp)] for a in CLASSES for rp in ev_reps if (a, rp) in by_rep]
                rot.append(ft_eval(cal, ev, 'R3%s 每动作%d次 rot%d' % ('c' if K == 1 else 'd', K, r_eval)))
            agg = {k: float(np.mean([x[k] for x in rot])) for k in rot[0]}
            lg('R3%s 每动作%d次 3轮换均值   PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f' % (
                'c' if K == 1 else 'd', K, agg['pck'], agg['mpjpe'], agg['ang'], agg['ang_all'],
                agg['e1'], agg['e3']))
        summary['fold%d' % t] = dict(R0=r0, R1=r1, R1all=rall)

    with open(osp.join(RES, 'setting2_reg_fewshot.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    with open(osp.join(RES, 'setting2_reg_fewshot_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
