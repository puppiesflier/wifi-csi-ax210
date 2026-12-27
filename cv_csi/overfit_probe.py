"""过拟合判别实验: 只用受试者1 的 1 个动作文件 + 1 个 stand 文件, 训练到过拟合。

目的 (回答 "动作跟不上是数据量不够, 还是 CSI 里根本没有手臂信息?"):
    在**训练集自身**上评估 —— 如果连这 2 个文件都拟合不好 (自校 E1 还是 ~0.05),
    说明不是样本少, 而是 CSI→手臂动作的信息/映射本身太弱;
    如果自校 E1 能被拉到接近 1, 说明信息在, 缺的是数据量 / 损失平衡。

用法:
    python overfit_probe.py --action both_lift --epochs 200
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
OUT = r'D:\WiFi-CSI\results\overfit_probe'
THR = 0.2 * 0.218
ARM = [3, 4, 6, 7]  # 右肘 右腕 左肘 左腕


def metrics(pred, y, mask, ds, ref):
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    m = T.metric_summary(pred, y, mask)
    refv = np.stack([ref[int(s)] for s in subj])
    dT = y - refv
    aT = np.linalg.norm(dT, axis=-1)
    dist = np.linalg.norm(pred - y, axis=-1)
    act_j = (aT > THR) & mask
    out = dict(pck20=m['pck20'], mpjpe=m['mpjpe'],
               e1_raw=float(np.linalg.norm(pred - refv, axis=-1)[act_j].mean()
                            / max(aT[act_j].mean(), 1e-12)) if act_j.sum() else float('nan'),
               active_pck=float((dist <= THR)[act_j].mean()) if act_j.sum() else float('nan'),
               n_active=int(act_j.sum()))
    arm_act = act_j[:, ARM]
    out['e1_arm_raw'] = float(
        np.linalg.norm(pred - refv, axis=-1)[:, ARM][arm_act].mean()
        / max(aT[:, ARM][arm_act].mean(), 1e-12)) if arm_act.sum() else float('nan')
    out['active_pck_arm'] = float((dist[:, ARM][arm_act] <= THR).mean()) \
        if arm_act.sum() else float('nan')
    # 自校准版 (需要 ds 里有 stand 窗口; arm-only 模式下没有则为 nan)
    cal = T.self_calib_ref(pred, subj, act)
    if cal:
        calv = np.stack([cal[int(s)] for s in subj])
        aPc = np.linalg.norm(pred - calv, axis=-1)
        out['e1'] = float(aPc[act_j].mean() / max(aT[act_j].mean(), 1e-12)) \
            if act_j.sum() else float('nan')
        out['e1_arm'] = float(aPc[:, ARM][arm_act].mean()
                              / max(aT[:, ARM][arm_act].mean(), 1e-12)) \
            if arm_act.sum() else float('nan')
    else:
        out['e1'] = float('nan')
        out['e1_arm'] = float('nan')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--action', default='both_lift')
    ap.add_argument('--file', default='1', help='受试者1 的第几个文件 (从 1 开始)')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--arm-only', action='store_true',
                    help='只保留手臂真值活跃的窗口 (去掉站立/手臂没动的窗口)')
    args = ap.parse_args()

    T.seed_all(args.seed)
    recs_all = T.load_records(NEW)
    ref = T.standing_ref_poses(recs_all)

    lifts = [r for r in recs_all if r['subject'] == 1 and r['action'] == args.action]
    stands = [r for r in recs_all if r['subject'] == 1 and r['action'] == 'stand']
    lift = lifts[int(args.file) - 1]
    stand = stands[0]
    recs = [stand, lift]
    print("训练文件: %s  (%d 帧)  +  %s  (%d 帧)"
          % (stand['file'], len(stand['ts']), lift['file'], len(lift['ts'])))

    prep = T.fit_preprocessing(recs, feat='ampdiff', norm='perlink')
    ds = T.SeqDataset(recs, prep, stride=args.stride, dual=True)
    ds.attach(prep)
    print("窗口数: %d (stride=%d)" % (len(ds), args.stride))
    if args.arm_only:
        keep = []
        for (ri, st, en) in ds.samples:
            r = ds.records[ri]
            dv = np.linalg.norm(r['kps'][en] - ref[r['subject']], axis=-1)
            if (dv[ARM] > THR).any():
                keep.append((ri, st, en))
        print("arm-only 过滤: %d -> %d 窗口 (只保留手臂真值活跃的窗口)"
              % (len(ds.samples), len(keep)))
        ds.samples = keep
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    print("  stand 窗口 %d / %s 窗口 %d"
          % ((act == 'stand').sum(), args.action, (act == args.action).sum()))

    model = T.DualBranchPoseModel(
        dropout=0.0, residual=True, mean_pose=prep['mean_pose'],
        in_dim=prep['csi_mean'].shape[0],
        diff_dim=prep['prep_diff']['csi_mean'].shape[0],
        with_motion_head=False, arch='native')
    rep = model.load_official(T.PRETRAINED)
    print("官方 backbone (dual native): %d 张量, missing=%s"
          % (rep['tensors'], rep['missing_keys']))

    groups = []
    for br in (model.branch_amp, model.branch_diff):
        groups += [dict(params=br.cnn.parameters(), lr=1e-3),
                   dict(params=br.up.parameters(), lr=1e-3),
                   dict(params=br.residual_blocks.parameters(), lr=1e-3),
                   dict(params=br.attention.parameters(), lr=1e-5),
                   dict(params=br.decoder.parameters(), lr=1e-5)]
    groups += [dict(params=model.gate.parameters(), lr=1e-3)]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    loader = DataLoader(ds, batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    # 欠训练基线: 初始化时 (=官方权重 + mean_pose 残差) 的指标
    p0, y0, m0 = T.predict(model, ds, dual=True)
    m0r = metrics(p0, y0, m0, ds, ref)
    print("\n[ep   0] init  PCK %.4f  MPJPE %.4f  E1raw %.3f  活跃PCK %.3f  "
          "手臂E1raw %.3f" % (m0r['pck20'], m0r['mpjpe'], m0r['e1_raw'],
                            m0r['active_pck'], m0r['e1_arm_raw']))

    hist = []
    warmup = 2
    bbs = []
    for br in (model.branch_amp, model.branch_diff):
        bbs += [br.attention, br.decoder]
    for ep in range(1, args.epochs + 1):
        model.train()
        # 与主训练脚本完全一致: 前 warmup 轮冻结官方 decoder; BN 全程 eval (只用域统计)
        for bb in bbs:
            for p in bb.parameters():
                p.requires_grad_(ep > warmup)
            if ep <= warmup:
                bb.eval()
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        tot, cnt = 0.0, 0
        for xa, xd, y, mask, idx in loader:
            pred = model(xa, xd)
            loss = T.masked_loss(pred, y, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); cnt += 1
        if ep % 20 == 0 or ep == 1 or ep == args.epochs:
            p, yy, mm = T.predict(model, ds, dual=True)
            r = metrics(p, yy, mm, ds, ref)
            r['epoch'] = ep; r['train_loss'] = tot / max(cnt, 1)
            hist.append(r)
            print("[ep %3d] loss %.4f  PCK %.4f  MPJPE %.4f  E1raw %.3f  "
                  "E1cal %.3f  活跃PCK %.3f  手臂E1raw %.3f  手臂活跃PCK %.3f"
                  % (ep, r['train_loss'], r['pck20'], r['mpjpe'], r['e1_raw'],
                     r['e1'], r['active_pck'], r['e1_arm_raw'],
                     r['active_pck_arm']),
                  flush=True)

    os.makedirs(OUT, exist_ok=True)
    fn = 'probe_%s_f%s%s.json' % (args.action, args.file,
                                  '_armonly' if args.arm_only else '')
    with open(osp.join(OUT, fn), 'w', encoding='utf-8') as f:
        json.dump(dict(args=vars(args), init=m0r, hist=hist,
                       list_dir=lift['file'], stand_file=stand['file']), f,
                  ensure_ascii=False, indent=2, default=float)
    print("\n结果 -> %s" % osp.join(OUT, fn))


if __name__ == '__main__':
    main()
