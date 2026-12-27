"""AX210 混合版训练 + 三条门槛验收。

模型: AX210 原生 TCN (192输入, groups=8, 从零训练) + 官方下游 (严格加载181个张量)

    python train_ax210_hybrid.py --epochs 80 --window-sec 2.0 --bout-align \
        --input-norm train_channel_zscore --out D:\\WiFi-CSI\\results\\wiflow_ax210_hybrid

关键选项:
  --no-residual  不加 mean_pose 残差基线 (让模型直接输出绝对姿态)
  --time-mode    last = 取时间轴末帧 (默认); avg = 官方的时间池化
  --freeze-downstream  冻结下游, 只训 TCN (下游是官方的, 输入分布变了可能需要)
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
from train_ax210_native import (load_records, split_scheme_b, fit_preprocessing,
                               SeqDataset, predict, metric_summary, masked_loss,
                               group_sensitivity, seed_all, SEED, ACTION_CN)
from wiflow_ax210_hybrid import AX210HybridPoseModel

DATA = r"D:\WiFi-CSI\cv_csi\tata"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\wiflow_ax210_hybrid")
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-sec', type=float, default=0.25)
    ap.add_argument('--label-mode', default='last', choices=['last', 'mean'])
    ap.add_argument('--input-norm', default='train_channel_zscore')
    ap.add_argument('--bout-align', action='store_true')
    ap.add_argument('--residual', action='store_true')
    ap.add_argument('--no-residual', action='store_true')
    ap.add_argument('--time-mode', default='last', choices=['last', 'avg'])
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tcn-lr', type=float, default=1e-3)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--freeze-downstream', action='store_true')
    args = ap.parse_args()

    seed_all(SEED)
    os.makedirs(args.out, exist_ok=True)
    records = load_records(args.data)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    use_residual = args.residual and not args.no_residual
    print("=" * 78, flush=True)
    print("AX210 混合版: 原生 TCN (192, groups=8, 从零) + 官方下游 (严格加载181张量)", flush=True)
    print("=" * 78, flush=True)
    print("方案B: train=受试者1+2 | val=受试者1部分 | test=受试者3", flush=True)
    print("窗口 %.2fs | 标签=%s | 归一化=%s | bout对齐=%s | 残差=%s | 时间轴=%s | 冻结下游=%s"
          % (args.window_sec, args.label_mode, args.input_norm, args.bout_align,
             use_residual, args.time_mode, args.freeze_downstream), flush=True)
    print("记录 train %d / val %d / test %d"
          % (len(train_recs), len(val_recs), len(test_recs)), flush=True)

    prep = fit_preprocessing(train_recs)
    kw = dict(input_norm=args.input_norm, label_mode=args.label_mode)
    ds_tr = SeqDataset(train_recs, prep, args.window_sec, args.stride_sec, args.bout_align, **kw)
    ds_va = SeqDataset(val_recs, prep, args.window_sec, args.stride_sec, args.bout_align, **kw)
    ds_te = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align, **kw)
    print("窗口数 train %d / val %d / test %d (每窗 %d 帧)"
          % (len(ds_tr), len(ds_va), len(ds_te),
             ds_tr.samples[0][2] - ds_tr.samples[0][1] + 1), flush=True)
    if not ds_tr.samples:
        raise SystemExit("没有可用窗口")

    model = AX210HybridPoseModel(dropout=args.dropout, time_mode=args.time_mode)
    rep = model.load_downstream_from_official()
    print("官方下游权重: 加载 %d 张量 | TCN 从零训练 %d 张量" %
          (rep['loaded'], rep['tcn_from_scratch']), flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    print("参数量 %.2fM" % (n_par / 1e6), flush=True)

    tcn_params = list(model.tcn.parameters())
    down_params = [p for n, p in model.named_parameters() if not n.startswith('tcn.')]
    groups = [dict(params=tcn_params, lr=args.tcn_lr)]
    if not args.freeze_downstream:
        groups.append(dict(params=down_params, lr=args.lr))
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    yv, mv = ds_va.labels()
    val_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yv), 0), yv, mv)

    best = dict(pck=-1.0, mpjpe=1e9, ep=0, state=None)
    t0 = time.time()
    print("\n--- 训练 ---", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.freeze_downstream:
            for n, p in model.named_parameters():
                if not n.startswith('tcn.'):
                    p.requires_grad_(False)
        tot, cnt = 0.0, 0
        for x, y, mask, _ in loader:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            if use_residual:
                out = out + torch.tensor(prep['mean_pose'], dtype=torch.float32)
            loss = masked_loss(out, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot += float(loss.detach()); cnt += 1
        pv, _, _ = predict(model, ds_va)
        if use_residual:
            pv = pv + prep['mean_pose'][None]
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
                'residual': use_residual, 'time_mode': args.time_mode,
                'arch': 'AX210 hybrid: 原生TCN(192,groups=8,从零) + 官方下游(严格加载)',
                'best_epoch': best['ep'], 'scheme': 'B'},
               osp.join(args.out, 'best_pose_model.pth'))

    def add_res(p):
        return p + prep['mean_pose'][None] if use_residual else p

    # ---- 验收 ----
    print("\n" + "=" * 78, flush=True)
    print("TEST 验收 (受试者3)", flush=True)
    print("=" * 78, flush=True)
    pt, yt, mt = predict(model, ds_te)
    pt = add_res(pt)
    t_model = metric_summary(pt, yt, mt)
    t_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    dss = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                     mode="static", **kw)
    pst, _, _ = predict(model, dss)
    t_static = metric_summary(add_res(pst), yt, mt)
    perm = np.random.default_rng(0).permutation(len(ds_te.samples))
    dsh = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                     mode="paired", perm=perm, **kw)
    psh, _, _ = predict(model, dsh)
    t_shuf = metric_summary(add_res(psh), yt, mt)

    gs = t_model['pck20'] - t_static['pck20']
    gm = t_model['pck20'] - t_mean['pck20']
    gsh = t_model['pck20'] - t_shuf['pck20']
    print("  真实 CSI      PCK@20 %.4f  MPJPE %.4f" % (t_model['pck20'], t_model['mpjpe']), flush=True)
    print("  mean_pose     PCK@20 %.4f  MPJPE %.4f  (门槛A)" % (t_mean['pck20'], t_mean['mpjpe']), flush=True)
    print("  静态基线 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B)" % (t_static['pck20'], t_static['mpjpe']), flush=True)
    print("  配对打乱 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B2)" % (t_shuf['pck20'], t_shuf['mpjpe']), flush=True)
    print("  增益: Δ静态 %+.4f | Δmean %+.4f | Δ配对打乱 %+.4f" % (gs, gm, gsh), flush=True)
    ok_a, ok_b, ok_b2 = gm > .02, gs > .02, gsh > .02
    print("  门槛A %s | 门槛B %s | 门槛B2 %s"
          % ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
             "PASS" if ok_b2 else "FAIL"), flush=True)

    resp = group_sensitivity(model, ds_te)
    print("\n  分组敏感度: " + " ".join("%d:%.4f" % (i, v) for i, v in enumerate(resp)), flush=True)

    acts = np.array([ds_te.records[ri]['action'] for ri, _, _ in ds_te.samples])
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

    with open(osp.join(args.out, 'per_action.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['action', 'action_cn', 'n_windows', 'pck20', 'mpjpe'])
        w.writeheader()
        for a, m in by_action.items():
            w.writerow(dict(action=a, action_cn=ACTION_CN.get(a, a),
                            n_windows=m['n_windows'], pck20=m['pck20'], mpjpe=m['mpjpe']))

    np.savez_compressed(
        osp.join(args.out, 'preds_test.npz'),
        pred=pt, Y=yt, mask=mt,
        src=np.array([ds_te.records[ri]['file'] for ri, _, _ in ds_te.samples]),
        frame=np.array([en for _, _, en in ds_te.samples]),
        t=np.array([float(ds_te.records[ri]['ts'][en] - ds_te.records[ri]['ts'][0])
                    for ri, _, en in ds_te.samples]),
        action=acts,
        subject=np.array([ds_te.records[ri]['subject'] for ri, _, _ in ds_te.samples]),
        Y_abs=np.array([ds_te.records[ri]['original_kps'][en] for ri, _, en in ds_te.samples],
                       np.float32),
        pred_static=add_res(pst), pred_shuffle=add_res(psh),
        pred_mean_pose=np.repeat(prep['mean_pose'][None], len(yt), 0))

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维)',
                   arch='AX210 hybrid: 原生TCN(192,groups=8,从零) + 官方下游(严格加载181张量)',
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, stride_sec=args.stride_sec,
                   label_mode=args.label_mode, input_norm=args.input_norm,
                   bout_align=args.bout_align, residual=use_residual,
                   time_mode=args.time_mode, freeze_downstream=args.freeze_downstream,
                   params_m=round(n_par / 1e6, 3),
                   n_train=len(ds_tr), n_val=len(ds_va), n_test=len(ds_te),
                   test_real_csi=t_model, test_mean_pose=t_mean,
                   test_static_baseline=t_static, test_paired_shuffle=t_shuf,
                   gain_vs_static=round(gs, 4), gain_vs_mean_pose=round(gm, 4),
                   gain_vs_paired=round(gsh, 4),
                   gate_A_beat_mean_pose=bool(ok_a), gate_B_beat_static=bool(ok_b),
                   gate_B2_beat_paired=bool(ok_b2),
                   group_sensitivity=[round(v, 5) for v in resp],
                   dispersion_ratio=round(disp / max(disp_t, 1e-9), 4),
                   test_by_action=by_action, best_epoch=best['ep'], val_pck20=best['pck'])
    with open(osp.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % args.out, flush=True)


if __name__ == '__main__':
    main()
