"""AX210 A/B/C/D 四臂对照训练 + 三条门槛验收。

对照矩阵 (交付包 §4.9 的 A/B/C/D, 但加了一档 C1 用来解混淆)
----------------------------------------------------------------
臂   源        特征        frames  pool   隔离出的变量
---  --------  ----------  ------  -----  ---------------------------
A    20fps     幅度        40      none   基线 (复现上一轮)
B    20fps     幅度+相位   40      none   相位在低帧率下无用 (预期无提升)
C1   native   幅度        40      mean   形状同 A, 只多了"窗内降噪"
C2   native   幅度        138     none   只多了"时序采样点"(3.45x)
D2   native   幅度+相位   138     mean   时序采样点 + 降噪 + 相位

为什么 frames 和 pool 要分开
---------------------------
TCN 感受野是 31 帧 (dilation 1/2/4/8)。若 A 用 40 帧、C2 也用 40 帧,
C2 每帧只覆盖 0.53ms 而 A 覆盖 50ms —— 两者"看到的物理时间"差 100 倍,
收益归因不了。把 frames 固定住, 再用 pool 决定是抽样还是平均, 才能
把"降噪收益"和"时序分辨率收益"分开。

    A  (20fps, 40帧, none)  <- 每帧 50ms, 无降噪
    C1 (native, 40帧, mean)  <- 每帧 50ms, 275->50ms 桶平均 = 降噪
    C2 (native,138帧, none)  <- 每帧 14.5ms, 无降噪, 采样点多 3.45x
    D2 (native,138帧, mean)  <- 每帧 14.5ms, 桶内平均, 再加相位

三条门槛 (与上一轮同口径, 便于对比)
    A. 真实 CSI > mean_pose 基线
    B. 真实 CSI > 静态基线 CSI (窗口换成静态多径, 零动作动态)
    B2. 真实 CSI > 配对打乱 CSI (保留窗口内容, 换掉标签对应)
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import (load_records, split_scheme_b, fit_preprocessing,
                        SeqDataset, ACTION_CN)
from wiflow_ax210_hybrid import AX210HybridPoseModel

SEED = 42


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def metric_summary(pred, y, mask):
    dist = np.linalg.norm(pred - y, axis=-1)
    scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    eligible = mask[:, 2] & mask[:, 12] & (scale > .01)
    pck_mask = mask & eligible[:, None]
    kp_count = int(mask.sum()); pck_count = int(pck_mask.sum())
    correct = (dist <= .2 * scale[:, None]) & pck_mask
    return dict(n_windows=int(len(y)), valid_keypoints=kp_count,
                pck20=float(correct.sum() / pck_count) if pck_count else None,
                mpjpe=float(dist[mask].mean()) if kp_count else None)


def masked_loss(pred, target, mask):
    losses = F.smooth_l1_loss(pred, target, reduction='none', beta=.05).mean(-1)
    return (losses * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model, ds, batch=128):
    model.eval()
    pp, yy, mm = [], [], []
    for x, y, m, _ in DataLoader(ds, batch_size=batch, shuffle=False):
        p = model(x).numpy()
        if not np.isfinite(p).all():
            raise ValueError('nonfinite prediction')
        pp.append(p); yy.append(y.numpy()); mm.append(m.numpy())
    return np.concatenate(pp), np.concatenate(yy), np.concatenate(mm)


def group_sensitivity(model, ds, n_groups):
    """分组敏感度: 扰动每个通道组, 看输出变化。"""
    ri, start, end, _ = ds.samples[0]
    r = ds.records[ri]
    real = r['X'][start:end + 1]
    mu = np.asarray(ds.prep_mean); sd = np.asarray(ds.prep_std)
    per = max(1, real.shape[1] // n_groups)

    def prep_in(seg):
        return torch.tensor(((seg - mu) / sd).T.copy()[None], dtype=torch.float32)

    with torch.no_grad():
        base = model(prep_in(real)).numpy()[0]
        resp = []
        for g in range(n_groups):
            x = prep_in(real).clone()
            x[0, g * per:(g + 1) * per, :] += 0.5
            o = model(x).numpy()[0]
            resp.append(float(np.linalg.norm(o - base)))
    return resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True,
                    choices=['A', 'B', 'C1', 'C2', 'D2', 'D1'],
                    help='A=20fps/40/none/mag  B=20fps/40/none/mag+phase  '
                         'C1=native/40/mean/mag  C2=native/138/none/mag  '
                         'D1=native/40/mean/mag+phase  D2=native/138/mean/mag+phase')
    ap.add_argument('--out', default=None)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-sec', type=float, default=0.25)
    ap.add_argument('--label-mode', default='last', choices=['last', 'mean'])
    ap.add_argument('--input-norm', default='train_channel_zscore')
    ap.add_argument('--bout-align', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tcn-lr', type=float, default=1e-3)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=SEED,
                    help='随机种子。用于测量 test 集上的统计噪声: '
                         '同一配置换种子重训, 看 test PCK 波动多大')
    args = ap.parse_args()

    # ---- 臂配置表 ----
    ARMS = {
        'A':  dict(source='20fps',  feature='mag',       frames=40,  pool='none'),
        'B':  dict(source='20fps',  feature='mag_phase', frames=40,  pool='none'),
        'C1': dict(source='native', feature='mag',       frames=40,  pool='mean'),
        'C2': dict(source='native', feature='mag',       frames=138, pool='none'),
        'D1': dict(source='native', feature='mag_phase', frames=40,  pool='mean'),
        'D2': dict(source='native', feature='mag_phase', frames=138, pool='mean'),
    }
    cfg = ARMS[args.arm]
    out = args.out or (r"D:\WiFi-CSI\results\wiflow_arm" + args.arm)
    if args.seed != SEED:
        out = out + "_seed%d" % args.seed
    os.makedirs(out, exist_ok=True)

    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    print("=" * 78, flush=True)
    print("臂 %s | 源=%s 特征=%s frames=%d pool=%s" %
          (args.arm, cfg['source'], cfg['feature'], cfg['frames'], cfg['pool']), flush=True)
    print("窗口 %.2fs stride %.2fs | 标签=%s | 归一化=%s | bout对齐=%s" %
          (args.window_sec, args.stride_sec, args.label_mode,
           args.input_norm, args.bout_align), flush=True)
    print("=" * 78, flush=True)

    records = load_records(source=cfg['source'], feature=cfg['feature'])
    train_recs, val_recs, test_recs = split_scheme_b(records)
    print("记录 train %d / val %d / test %d" %
          (len(train_recs), len(val_recs), len(test_recs)), flush=True)
    src_fps = records[0]['src_fps'] if records else 0
    print("源帧率 %.1f fps | 每帧物理时长 %.2f ms" %
          (src_fps or 0, 1000.0 / (src_fps or 1)), flush=True)

    prep = fit_preprocessing(train_recs)
    kw = dict(input_norm=args.input_norm, label_mode=args.label_mode,
              frames=cfg['frames'], pool=cfg['pool'])
    ds_tr = SeqDataset(train_recs, prep, args.window_sec, args.stride_sec,
                       args.bout_align, **kw)
    ds_va = SeqDataset(val_recs, prep, args.window_sec, args.stride_sec,
                       args.bout_align, **kw)
    ds_te = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec,
                       args.bout_align, **kw)
    print("窗口数 train %d / val %d / test %d (每窗 %d 帧, 覆盖 %.2fs)" %
          (len(ds_tr), len(ds_va), len(ds_te), cfg['frames'], args.window_sec),
          flush=True)
    if not ds_tr.samples:
        raise SystemExit("没有可用窗口")

    dim = train_recs[0]['X'].shape[1]
    groups = 8 if dim % 8 == 0 else (16 if dim % 16 == 0 else 1)
    model = AX210HybridPoseModel(dropout=args.dropout, time_mode="last",
                                 num_inputs=dim)
    rep = model.load_downstream_from_official()
    print("输入维度 %d, TCN groups=%d | 官方下游加载 %d 张量, TCN 从零 %d" %
          (dim, groups, rep['loaded'], rep['tcn_from_scratch']), flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    print("参数量 %.2fM" % (n_par / 1e6), flush=True)

    tcn_params = list(model.tcn.parameters())
    down_params = [p for n, p in model.named_parameters() if not n.startswith('tcn.')]
    opt = torch.optim.AdamW([dict(params=tcn_params, lr=args.tcn_lr),
                              dict(params=down_params, lr=args.lr)],
                             weight_decay=1e-4)
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    yv, mv = ds_va.labels()

    best = dict(pck=-1.0, mpjpe=1e9, ep=0, state=None)
    t0 = time.time()
    print("\n--- 训练 ---", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt = 0.0, 0
        for x, y, mask, _ in loader:
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()); cnt += 1
        pv, _, _ = predict(model, ds_va)
        met = metric_summary(pv, yv, mv)
        if (met['pck20'] or 0) > best['pck']:
            best = dict(pck=met['pck20'], mpjpe=met['mpjpe'], ep=ep,
                        state={k: v.clone() for k, v in model.state_dict().items()})
        if ep % 5 == 0 or ep == 1:
            print("ep %2d loss %.4f val pck20 %.4f mpjpe %.4f (best %.4f @ep%d, %.0fs)"
                  % (ep, tot / max(cnt, 1), met['pck20'] or 0, met['mpjpe'] or 0,
                     best['pck'], best['ep'], time.time() - t0), flush=True)

    model.load_state_dict(best['state'])
    print("\n采纳 epoch %d (val pck20 %.4f)" % (best['ep'], best['pck']), flush=True)
    torch.save({'state_dict': model.state_dict(), 'preprocessing': prep,
                'action_cn': ACTION_CN, 'window_sec': args.window_sec,
                'stride_sec': args.stride_sec, 'label_mode': args.label_mode,
                'input_norm': args.input_norm, 'bout_align': args.bout_align,
                'arm': args.arm, 'arm_cfg': cfg, 'best_epoch': best['ep'],
                'arch': 'AX210 hybrid: 原生TCN(%d输入,groups=%d,从零) + 官方下游' % (dim, groups),
                'scheme': 'B'}, osp.join(out, 'best_pose_model.pth'))

    # ---- 三门槛验收 ----
    print("\n" + "=" * 78, flush=True)
    print("TEST 验收 (受试者3)", flush=True)
    print("=" * 78, flush=True)
    pt, yt, mt = predict(model, ds_te)
    t_model = metric_summary(pt, yt, mt)
    t_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    dss = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec,
                     args.bout_align, mode="static", **kw)
    pst, _, _ = predict(model, dss)
    t_static = metric_summary(pst, yt, mt)
    perm = np.random.default_rng(0).permutation(len(ds_te.samples))
    dsh = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec,
                     args.bout_align, mode="paired", perm=perm, **kw)
    psh, _, _ = predict(model, dsh)
    t_shuf = metric_summary(psh, yt, mt)

    gs = t_model['pck20'] - t_static['pck20']
    gm = t_model['pck20'] - t_mean['pck20']
    gsh = t_model['pck20'] - t_shuf['pck20']
    print("  真实 CSI      PCK@20 %.4f  MPJPE %.4f" % (t_model['pck20'], t_model['mpjpe']), flush=True)
    print("  mean_pose     PCK@20 %.4f  MPJPE %.4f  (门槛A)" % (t_mean['pck20'], t_mean['mpjpe']), flush=True)
    print("  静态基线 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B)" % (t_static['pck20'], t_static['mpjpe']), flush=True)
    print("  配对打乱 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B2)" % (t_shuf['pck20'], t_shuf['mpjpe']), flush=True)
    print("  增益: Δ静态 %+.4f | Δmean %+.4f | Δ配对打乱 %+.4f" % (gs, gm, gsh), flush=True)
    ok_a, ok_b, ok_b2 = gm > .02, gs > .02, gsh > .02
    print("  门槛A %s | 门槛B %s | 门槛B2 %s" %
          ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
           "PASS" if ok_b2 else "FAIL"), flush=True)

    resp = group_sensitivity(model, ds_te, groups)
    print("\n  分组敏感度: " + " ".join("%d:%.4f" % (i, v) for i, v in enumerate(resp)), flush=True)

    acts = np.array([ds_te.records[ri]['action'] for ri, _, _, _ in ds_te.samples])
    by_action = {}
    for a in sorted(set(acts.tolist())):
        idx = np.flatnonzero(acts == a)
        by_action[a] = metric_summary(pt[idx], yt[idx], mt[idx])
    print("\n  逐动作:", flush=True)
    for a, m in by_action.items():
        print("    %-10s 窗口 %3d  PCK@20 %.4f  MPJPE %.4f"
              % (ACTION_CN.get(a, a), m['n_windows'], m['pck20'] or 0, m['mpjpe'] or 0), flush=True)

    disp = float(pt.std(axis=0).mean()); disp_t = float(yt.std(axis=0).mean())
    print("\n  预测离散度 %.5f | 真值 %.5f | 比值 %.3f" % (disp, disp_t, disp / max(disp_t, 1e-9)), flush=True)

    with open(osp.join(out, 'per_action.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['action', 'action_cn', 'n_windows', 'pck20', 'mpjpe'])
        w.writeheader()
        for a, m in by_action.items():
            w.writerow(dict(action=a, action_cn=ACTION_CN.get(a, a),
                            n_windows=m['n_windows'], pck20=m['pck20'], mpjpe=m['mpjpe']))

    np.savez_compressed(
        osp.join(out, 'preds_test.npz'),
        pred=pt, Y=yt, mask=mt,
        src=np.array([ds_te.records[ri]['file'] for ri, _, _, _ in ds_te.samples]),
        frame=np.array([en for _, _, en, _ in ds_te.samples]),
        t=np.array([float(ds_te.records[ri]['ts'][en] - ds_te.records[ri]['ts'][0])
                    for ri, _, en, _ in ds_te.samples]),
        action=acts,
        subject=np.array([ds_te.records[ri]['subject'] for ri, _, _, _ in ds_te.samples]),
        Y_abs=np.array([ds_te.records[ri]['original_kps'][en] for ri, _, en, _ in ds_te.samples],
                       np.float32),
        pred_static=pst, pred_shuffle=psh,
        pred_mean_pose=np.repeat(prep['mean_pose'][None], len(yt), 0))

    summary = dict(arm=args.arm, arm_cfg=cfg, scheme='B', seed=args.seed,
                   hardware='AX210 网卡 x2 (192维/臂)',
                   source=cfg['source'], feature=cfg['feature'],
                   frames=cfg['frames'], pool=cfg['pool'],
                   src_fps=src_fps, frame_ms=1000.0 / (src_fps or 1),
                   window_sec=args.window_sec, stride_sec=args.stride_sec,
                   label_mode=args.label_mode, input_norm=args.input_norm,
                   bout_align=args.bout_align,
                   params_m=round(n_par / 1e6, 3), tcn_groups=groups, dim=dim,
                   n_train=len(ds_tr), n_val=len(ds_va), n_test=len(ds_te),
                   test_real_csi=t_model, test_mean_pose=t_mean,
                   test_static_baseline=t_static, test_paired_shuffle=t_shuf,
                   gain_vs_static=round(gs, 4), gain_vs_mean_pose=round(gm, 4),
                   gain_vs_paired=round(gsh, 4),
                   gate_A_beat_mean_pose=bool(ok_a), gate_B_beat_static=bool(ok_b),
                   gate_B2_beat_paired=bool(ok_b2),
                   group_sensitivity=[round(v, 5) for v in resp],
                   dispersion_ratio=round(disp / max(disp_t, 1e-9), 4),
                   test_by_action=by_action, best_epoch=best['ep'],
                   val_pck20=best['pck'])
    with open(osp.join(out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % out, flush=True)


if __name__ == '__main__':
    main()
