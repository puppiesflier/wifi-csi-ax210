"""AX210 混合版 v2: 标签取**动作峰值帧**, 窗口以峰值为中心。

上一版失败的原因 (已用 probe_peak.py 定量确认)
---------------------------------------------
窗口末帧标签指向"站姿": 动作在窗口中间发生, 到末帧人已经回到站姿。
    bend 类: 末帧离站姿 0.0976, 而峰值帧离站姿 0.8794 (差 9 倍)
    11/12 类的"末帧"都比"峰值"更接近站姿
=> 模型看到 CSI 里的动作动态, 却被要求输出站姿。信号和标签互相矛盾,
   模型只能学一个折中值, 于是 PCK 低于 mean_pose 基线。

本版做法
--------
* 用姿态运动量找出每个动作区间的**峰值帧** (动作幅度最大的瞬间)
* 标签 = 峰值帧的姿态 (而不是窗口末帧)
* 窗口**以峰值帧为中心** (峰值在窗口中间, 让因果 TCN 用前后的信息)
* 输出仍取时间轴末帧 -> 但由于窗口以峰值居中, 末帧已接近峰值;
  或者更稳妥: 输出取**峰值位置对应的特征**, 即用 avg_pool 但把
  窗口缩短到动作持续时间附近。

先用"窗口以峰值居中 + 标签=峰值"验证。若还不够, 再考虑输出端也取峰值。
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
                               predict, metric_summary, masked_loss,
                               group_sensitivity, seed_all, SEED, ACTION_CN,
                               motion_bouts, canonicalize_pose)
from wiflow_ax210_hybrid import AX210HybridPoseModel

DATA = r"D:\WiFi-CSI\cv_csi\tata"


def motion_profile(kps, vis):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    return np.convolve(s, np.ones(10) / 10, mode="same")


def peak_frames(recs):
    """为每段记录算出 (峰值帧索引, 峰值时刻)。"""
    out = []
    for r in recs:
        sm = motion_profile(r['original_kps'], r['vis'])
        n = min(len(sm), len(r['ts']) - 1)
        sm = sm[:n]
        regs = r['bouts']
        if not regs:
            out.append(None)
            continue
        # 找运动量最大的那个区间里的峰值帧
        best_t, best_v = None, -1
        for a, b in regs:
            m = (r['ts'] - r['ts'][0]) >= a
            m &= (r['ts'] - r['ts'][0]) <= b
            m = m[:len(sm)]
            if not m.any():
                continue
            idx = int(np.argmax(sm[m]))
            if sm[m][idx] > best_v:
                best_v = float(sm[m][idx])
                best_t = int(np.flatnonzero(m)[idx])
        out.append(best_t)
    return out


class PeakDataset:
    """窗口以动作峰值为中心, 标签 = 峰值帧姿态。"""

    def __init__(self, records, prep, window_sec, stride_sec, peaks,
                 input_norm="train_channel_zscore", mode="real", perm=None):
        self.records = records
        self.peaks = peaks
        self.mode = mode
        self.input_norm = input_norm
        self.perm = perm
        self.prep_mean = np.asarray(prep['csi_mean'], np.float32)
        self.prep_std = np.asarray(prep['csi_std'], np.float32)
        self.samples = []
        self.masks = [r['label_mask'] for r in records]
        for ri, r in enumerate(records):
            pk = peaks[ri]
            if pk is None:
                continue
            w = max(4, int(round(window_sec * r['fps'])))
            # 窗口以峰值为中心, 步长在峰值附近滑动
            half = w // 2
            for shift in range(-half, w - half, max(1, int(round(stride_sec * r['fps'])))):
                start = pk - half + shift
                end = start + w - 1
                if start < 0 or end >= len(r['ts']):
                    continue
                if np.diff(r['ts'][start:end + 1]).max() > 0.5:
                    continue
                if not self.masks[ri][pk].any():
                    continue
                self.samples.append((ri, start, end, pk))

    def __len__(self):
        return len(self.samples)

    def labels(self):
        ys, ms = [], []
        for ri, start, end, pk in self.samples:
            ys.append(self.records[ri]['kps'][pk].astype('float32'))
            ms.append(self.masks[ri][pk])
        return np.asarray(ys), np.asarray(ms)

    def __getitem__(self, i):
        ri, start, end, pk = self.samples[i]
        r = self.records[ri]
        if self.mode == "paired" and self.perm is not None:
            ri2, s2, e2, _ = self.samples[self.perm[i]]
            real = self.records[ri2]['log'][s2:e2 + 1]
        else:
            real = r['log'][start:end + 1]
        if self.mode == "static":
            seg = np.tile(r['baseline'], (end - start + 1, 1))
        else:
            seg = real
        seg = (seg - self.prep_mean) / self.prep_std
        if self.input_norm == "winsor":
            mu = real.mean(axis=1, keepdims=True)
            sd = np.maximum(real.std(axis=1, keepdims=True), .01)
            seg = (seg - mu) / sd
        return (torch.from_numpy(seg.T.copy()),
                torch.from_numpy(r['kps'][pk].astype('float32')),
                torch.from_numpy(self.masks[ri][pk]), i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\wiflow_ax210_peak")
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-sec', type=float, default=0.5)
    ap.add_argument('--input-norm', default='train_channel_zscore')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tcn-lr', type=float, default=1e-3)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--freeze-downstream', action='store_true')
    args = ap.parse_args()

    seed_all(SEED)
    os.makedirs(args.out, exist_ok=True)
    records = load_records(args.data)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    peaks_all = peak_frames(records)
    # 建立 record -> peak 的映射 (用文件名作键, 避免 id() 与迭代顺序问题)
    peak_of = {r['file']: p for r, p in zip(records, peaks_all)}

    print("=" * 78, flush=True)
    print("AX210 混合版 v2: 标签=动作峰值帧, 窗口以峰值为中心", flush=True)
    print("=" * 78, flush=True)
    print("方案B: train=受试者1+2 | val=受试者1部分 | test=受试者3", flush=True)
    print("窗口 %.2fs stride %.2fs | 归一化=%s | 冻结下游=%s"
          % (args.window_sec, args.stride_sec, args.input_norm, args.freeze_downstream), flush=True)

    prep = fit_preprocessing(train_recs)
    # mean_pose 基线也用峰值帧口径 (label_mask 是每帧 (15,), 单帧取出后要保持 2D)
    ypk = np.concatenate([r['kps'][peak_of[r['file']]][None] for r in train_recs
                          if peak_of.get(r['file']) is not None], axis=0)
    mpk = np.concatenate([r['label_mask'][peak_of[r['file']]][None] for r in train_recs
                          if peak_of.get(r['file']) is not None], axis=0)
    prep['mean_pose'] = (np.where(mpk[..., None], ypk, 0).sum(0) /
                         np.maximum(mpk.sum(0)[:, None], 1)).astype('float32')

    ds_tr = PeakDataset(train_recs, prep, args.window_sec, args.stride_sec,
                        [peak_of.get(r['file']) for r in train_recs], args.input_norm)
    ds_va = PeakDataset(val_recs, prep, args.window_sec, args.stride_sec,
                        [peak_of.get(r['file']) for r in val_recs], args.input_norm)
    ds_te = PeakDataset(test_recs, prep, args.window_sec, args.stride_sec,
                        [peak_of.get(r['file']) for r in test_recs], args.input_norm)
    print("窗口数 train %d / val %d / test %d" % (len(ds_tr), len(ds_va), len(ds_te)), flush=True)
    if not ds_tr.samples:
        raise SystemExit("没有可用窗口")

    model = AX210HybridPoseModel(dropout=args.dropout, time_mode='last')
    rep = model.load_downstream_from_official()
    print("官方下游权重 %d 张量 | TCN 从零 %d 张量" % (rep['loaded'], rep['tcn_from_scratch']), flush=True)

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
    print("val mean_pose 基线 PCK@20 %.4f" % val_mean['pck20'], flush=True)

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
            loss = masked_loss(model(x), y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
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
                'stride_sec': args.stride_sec, 'input_norm': args.input_norm,
                'label': '动作峰值帧', 'window': '以峰值为中心',
                'best_epoch': best['ep'], 'scheme': 'B'},
               osp.join(args.out, 'best_pose_model.pth'))

    # ---- 验收 ----
    print("\n" + "=" * 78, flush=True)
    print("TEST 验收 (受试者3, 峰值帧口径)", flush=True)
    print("=" * 78, flush=True)
    pt, yt, mt = predict(model, ds_te)
    t_model = metric_summary(pt, yt, mt)
    t_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    dss = PeakDataset(test_recs, prep, args.window_sec, args.stride_sec,
                      [peak_of.get(r['file']) for r in test_recs], args.input_norm, mode="static")
    pst, _, _ = predict(model, dss)
    t_static = metric_summary(pst, yt, mt)
    perm = np.random.default_rng(0).permutation(len(ds_te.samples))
    dsh = PeakDataset(test_recs, prep, args.window_sec, args.stride_sec,
                      [peak_of.get(r['file']) for r in test_recs], args.input_norm,
                      mode="paired", perm=perm)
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
    print("  门槛A %s | 门槛B %s | 门槛B2 %s"
          % ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
             "PASS" if ok_b2 else "FAIL"), flush=True)

    resp = group_sensitivity(model, ds_te)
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

    with open(osp.join(args.out, 'per_action.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['action', 'action_cn', 'n_windows', 'pck20', 'mpjpe'])
        w.writeheader()
        for a, m in by_action.items():
            w.writerow(dict(action=a, action_cn=ACTION_CN.get(a, a),
                            n_windows=m['n_windows'], pck20=m['pck20'], mpjpe=m['mpjpe']))

    np.savez_compressed(
        osp.join(args.out, 'preds_test.npz'),
        pred=pt, Y=yt, mask=mt,
        src=np.array([ds_te.records[ri]['file'] for ri, _, _, _ in ds_te.samples]),
        frame=np.array([pk for _, _, _, pk in ds_te.samples]),
        t=np.array([float(ds_te.records[ri]['ts'][pk] - ds_te.records[ri]['ts'][0])
                    for ri, _, _, pk in ds_te.samples]),
        action=acts,
        subject=np.array([ds_te.records[ri]['subject'] for ri, _, _, _ in ds_te.samples]),
        Y_abs=np.array([ds_te.records[ri]['original_kps'][pk] for ri, _, _, pk in ds_te.samples],
                       np.float32),
        pred_static=pst, pred_shuffle=psh,
        pred_mean_pose=np.repeat(prep['mean_pose'][None], len(yt), 0))

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维)',
                   arch='AX210 hybrid v2: 原生TCN(192,groups=8,从零) + 官方下游(严格加载)',
                   label='动作峰值帧', window='以峰值为中心',
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, stride_sec=args.stride_sec,
                   input_norm=args.input_norm, freeze_downstream=args.freeze_downstream,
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
