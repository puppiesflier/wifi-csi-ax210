"""AX210 原生 backbone (192维直进 groups=8 分组卷积) 训练 + 三条门槛验收。

与官方 WiFlow 的关系:
    下游 (ConvBlock1 / 4x AsymmetricConvBlock / AxialAttention / decoder /
    avg_pool) 与官方逐行一致, 只是 TCN 换成 AX210 版:
      官方: 540 输入, groups=20 (Intel5300 的 18链路x30子载波), TCN[540,440,340,240]
      本版: 192 输入, groups=8  (AX210 实测的 24-tone 子块),  TCN[192,160,128,96]
    **从零训练**, 不加载官方权重 —— TCN 的输入维度和分组都变了, 官方权重
    的 295 个张量无法复用 (强行加载会把 540 通道的先验错配到 192 通道上,
    正是上一版失败的原因)。

验收三条门槛 (与上一版同一口径, 便于对比):
    A. 真实 CSI > mean_pose 基线
    B. 真实 CSI > 静态基线 CSI (窗口换成静态多径, 零动作动态)
    B2. 真实 CSI > 配对打乱 CSI (保留窗口内容, 换掉标签对应)
    附加: backbone 分组敏感度 (每组是否都被用到)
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
from wiflow_ax210 import AX210WiFlowPoseModel, AX210WithResidual, AX210_DIM

DATA = r"D:\WiFi-CSI\cv_csi\tata"
ACTION_CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "left_lift": "左抬手", "left_turn": "左转身",
    "lie": "躺下", "right_lift": "右抬手", "right_turn": "右转身",
    "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
}
VIS_THR = 0.5
MAX_GAP = 0.5
SEED = 42
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
def valid_mask(y, vis, thr=VIS_THR):
    return (vis >= thr) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)


def canonicalize_pose(y, vis, thr=VIS_THR):
    """身体相对目标: MidHip -> (0.3,0.3), |kps[2]-kps[12]| -> 0.218。
    官方 PCK 归一化基准就是 kps[2]-kps[12], 归一化后该尺度恒为 0.218。"""
    mask = valid_mask(y, vis, thr)
    ref = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (ref > .05)
    scale = np.where(anchors, .218 / np.maximum(ref, .05), 1.0).astype('float32')
    return (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32'), \
        mask & anchors[:, None], anchors


def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    """姿态运动量定位动作区间。"""
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    sm = np.convolve(s, np.ones(10) / 10, mode="same")
    t = (ts - ts[0])[:-1]
    lo = float(np.percentile(sm, 10)); hi = float(np.percentile(sm, 95))
    thr = lo + 0.35 * (hi - lo)
    act = sm > thr
    regs, st = [], None
    for i, a in enumerate(act):
        if a and st is None:
            st = i
        elif not a and st is not None:
            if t[i] - t[st] >= min_len:
                regs.append((t[st], t[i]))
            st = None
    if st is not None:
        regs.append((t[st], t[-1]))
    merged = []
    for a, b in regs:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def load_records(data_dir):
    recs = []
    for act in sorted(os.listdir(data_dir)):
        d = osp.join(data_dir, act)
        if not osp.isdir(d) or act not in ACTION_CN:
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.npz'):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], dtype=np.float32)
            ts = np.asarray(z["ts"], dtype=np.float64)
            kps = np.asarray(z["kps"], dtype=np.float32)
            vis = np.asarray(z["vis"], dtype=np.float32)
            n = min(len(csi), len(ts), len(kps), len(vis))
            if n < 20 or csi.shape[1] != AX210_DIM:
                continue
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            if not all(np.isfinite(a).all() for a in (csi, ts, kps, vis)):
                continue
            if np.any(np.diff(ts) <= 0):
                continue
            item = dict(action=act, subject=int(fn[0]), file=fn, ts=ts, vis=vis,
                        original_kps=kps.copy(),
                        log=np.log1p(np.maximum(csi, 0)).astype(np.float32))
            item['kps'], item['label_mask'], item['pose_anchor_valid'] = \
                canonicalize_pose(item['original_kps'], item['vis'])
            item['bouts'] = motion_bouts(item['original_kps'], item['vis'], item['ts'])
            item['baseline'] = np.median(item['log'], axis=0).astype(np.float32)
            item['fps'] = (n - 1) / float(ts[-1] - ts[0])
            recs.append(item)
    return recs


def split_scheme_b(records):
    """train = 受试者1+2, val = 受试者1 的部分文件, test = 受试者3。"""
    sub1 = [r for r in records if r['subject'] == 1]
    by_act = collections.defaultdict(list)
    for r in sub1:
        by_act[r['action']].append(r['file'])
    val_files = set()
    for act, fs in by_act.items():
        val_files.add(sorted(fs)[0])
    train, val, test = [], [], []
    for r in records:
        if r['subject'] == 3:
            test.append(r)
        elif r['subject'] == 2:
            train.append(r)
        elif r['file'] in val_files:
            val.append(r)
        else:
            train.append(r)
    return train, val, test


def fit_preprocessing(records):
    x = np.concatenate([r['log'] for r in records])
    y = np.concatenate([r['kps'] for r in records])
    m = np.concatenate([r['label_mask'] for r in records])
    pose = (np.where(m[..., None], y, 0).sum(0) / np.maximum(m.sum(0)[:, None], 1)).astype('float32')
    return dict(csi_mean=x.mean(axis=0).astype('float32'),
                csi_std=np.maximum(x.std(axis=0), .01).astype('float32'),
                mean_pose=pose)


class SeqDataset:
    """按物理秒数切窗。mode: real / static / shuffle / paired。"""

    def __init__(self, records, prep, window_sec, stride_sec, bout_align, mode="real",
                 input_norm="train_channel_zscore", label_mode="last", perm=None):
        self.records = records
        self.mode = mode
        self.input_norm = input_norm
        self.label_mode = label_mode
        self.prep_mean = np.asarray(prep['csi_mean'], np.float32)
        self.prep_std = np.asarray(prep['csi_std'], np.float32)
        self.samples = []
        self.masks = [r['label_mask'] for r in records]
        for ri, r in enumerate(records):
            w = max(4, int(round(window_sec * r['fps'])))
            st = max(1, int(round(stride_sec * r['fps'])))
            for start in range(0, len(r['ts']) - w + 1, st):
                end = start + w - 1
                if np.diff(r['ts'][start:end + 1]).max() > MAX_GAP:
                    continue
                if not self.masks[ri][end].any():
                    continue
                if bout_align and r['bouts']:
                    t0 = float(r['ts'][start] - r['ts'][0])
                    t1 = float(r['ts'][end] - r['ts'][0])
                    if not any(a - .15 <= t0 and t1 <= b + .15 for a, b in r['bouts']):
                        continue
                self.samples.append((ri, start, end))
        self.perm = perm

    def __len__(self):
        return len(self.samples)

    def labels(self):
        ys, ms = [], []
        for ri, start, end in self.samples:
            r = self.records[ri]
            if self.label_mode == "mean":
                kps = r['kps'][start:end + 1]
                msk = r['label_mask'][start:end + 1]
                ys.append((np.where(msk[..., None], kps, 0).sum(0) /
                           np.maximum(msk.sum(0)[:, None], 1)).astype('float32'))
                ms.append(msk.any(axis=0))
            else:
                ys.append(r['kps'][end].astype('float32'))
                ms.append(self.masks[ri][end])
        return np.asarray(ys), np.asarray(ms)

    def __getitem__(self, i):
        ri, start, end = self.samples[i]
        r = self.records[ri]
        if self.mode == "paired" and self.perm is not None:
            ri2, s2, e2 = self.samples[self.perm[i]]
            r2 = self.records[ri2]
            real = r2['log'][s2:e2 + 1]
        else:
            real = r['log'][start:end + 1]
        if self.mode == "static":
            seg = np.tile(r['baseline'], (end - start + 1, 1))
        elif self.mode == "shuffle":
            seg = real[rng.permutation(len(real))]
        else:
            seg = real
        seg = (seg - self.prep_mean) / self.prep_std
        if self.input_norm == "winsor":
            mu = real.mean(axis=1, keepdims=True)
            sd = np.maximum(real.std(axis=1, keepdims=True), .01)
            seg = (seg - mu) / sd
        if self.label_mode == "mean":
            kps = r['kps'][start:end + 1]
            msk = r['label_mask'][start:end + 1]
            tgt = (np.where(msk[..., None], kps, 0).sum(0) /
                   np.maximum(msk.sum(0)[:, None], 1)).astype('float32')
            m = msk.any(axis=0)
        else:
            tgt = r['kps'][end].astype('float32')
            m = self.masks[ri][end]
        return (torch.from_numpy(seg.T.copy()),
                torch.from_numpy(tgt), torch.from_numpy(m), i)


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


def group_sensitivity(model, ds):
    """分组敏感度: 扰动每个通道组, 看输出变化。

    AX210 版每组 24 通道 = 一个真实 24-tone 子块。若某些组响应为 0,
    说明模型压根没用那部分链路 —— 与上一版"第10/15组响应恰好0"同类问题。
    """
    ri, start, end = ds.samples[0]
    r = ds.records[ri]
    real = r['log'][start:end + 1]
    mu = np.asarray(ds.prep_mean); sd = np.asarray(ds.prep_std)

    def prep_in(seg):
        return torch.tensor(((seg - mu) / sd).T.copy()[None], dtype=torch.float32)

    with torch.no_grad():
        base = model(prep_in(real)).numpy()[0]
        resp = []
        for g in range(8):
            x = prep_in(real).clone()
            x[0, g * 24:(g + 1) * 24, :] += 0.5
            o = model(x).numpy()[0]
            resp.append(float(np.linalg.norm(o - base)))
    return resp


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\wiflow_ax210_native")
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-sec', type=float, default=0.25)
    ap.add_argument('--label-mode', default='last', choices=['last', 'mean'])
    ap.add_argument('--input-norm', default='train_channel_zscore')
    ap.add_argument('--bout-align', action='store_true')
    ap.add_argument('--residual', action='store_true')
    ap.add_argument('--no-residual', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--time-mode', default='last', choices=['last', 'avg'],
                    help='last = 取时间轴末帧 (与标签口径一致); avg = 官方的时间池化')
    args = ap.parse_args()

    seed_all(SEED)
    os.makedirs(args.out, exist_ok=True)
    records = load_records(args.data)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    print("=" * 76, flush=True)
    print("AX210 原生 backbone: 192维直进 groups=8 分组卷积 (从零训练)", flush=True)
    print("=" * 76, flush=True)
    print("方案B: train=受试者1+2 | val=受试者1部分 | test=受试者3", flush=True)
    print("窗口 %.2fs stride %.2fs | 标签=%s | 归一化=%s | bout对齐=%s | 残差=%s"
          % (args.window_sec, args.stride_sec, args.label_mode, args.input_norm,
             args.bout_align, not args.no_residual), flush=True)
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

    backbone = AX210WiFlowPoseModel(dropout=args.dropout, time_mode=args.time_mode)
    model = AX210WithResidual(backbone, prep['mean_pose'] if not args.no_residual else None)
    n_par = sum(p.numel() for p in model.parameters())
    print("模型参数量 %.2fM (官方 WiFlow 2.33M, 因为没有 540->240 的冗余通道)"
          % (n_par / 1e6), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    yv, mv = ds_va.labels()
    val_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yv), 0), yv, mv)

    best = dict(pck=-1.0, mpjpe=1e9, ep=0, state=None)
    t0 = time.time()
    print("\n--- 训练 (从零训练, 无预训练权重) ---", flush=True)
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
                'residual': not args.no_residual, 'best_epoch': best['ep'],
                'arch': 'AX210 native: 192输入 groups=8 (24通道/组), TCN[192,160,128,96]',
                'from_scratch': True, 'scheme': 'B'},
               osp.join(args.out, 'best_pose_model.pth'))

    # ---- 验收 ----
    print("\n" + "=" * 76, flush=True)
    print("TEST 验收 (受试者3)", flush=True)
    print("=" * 76, flush=True)
    pt, yt, mt = predict(model, ds_te)
    t_model = metric_summary(pt, yt, mt)
    t_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    dss = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                     mode="static", **kw)
    pst, _, _ = predict(model, dss)
    t_static = metric_summary(pst, yt, mt)
    perm = np.random.default_rng(0).permutation(len(ds_te.samples))
    dsh = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                     mode="paired", perm=perm, **kw)
    psh, _, _ = predict(model, dsh)
    t_shuf = metric_summary(psh, yt, mt)

    gs = t_model['pck20'] - t_static['pck20']
    gm = t_model['pck20'] - t_mean['pck20']
    gsh = t_model['pck20'] - t_shuf['pck20']
    print("  真实 CSI      PCK@20 %.4f  MPJPE %.4f" % (t_model['pck20'], t_model['mpjpe']), flush=True)
    print("  mean_pose     PCK@20 %.4f  MPJPE %.4f  (门槛A)" % (t_mean['pck20'], t_mean['mpjpe']), flush=True)
    print("  静态基线 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B: 零动作动态)" % (t_static['pck20'], t_static['mpjpe']), flush=True)
    print("  配对打乱 CSI  PCK@20 %.4f  MPJPE %.4f  (门槛B2: 换掉标签对应)" % (t_shuf['pck20'], t_shuf['mpjpe']), flush=True)
    print("  增益: Δ静态 %+.4f | Δmean %+.4f | Δ配对打乱 %+.4f" % (gs, gm, gsh), flush=True)
    ok_a, ok_b, ok_b2 = gm > .02, gs > .02, gsh > .02
    print("  门槛A %s | 门槛B %s | 门槛B2 %s"
          % ("PASS" if ok_a else "FAIL", "PASS" if ok_b else "FAIL",
             "PASS" if ok_b2 else "FAIL"), flush=True)

    resp = group_sensitivity(model, ds_te)
    print("\n  分组敏感度 (每组24通道, 扰动后输出变化):", flush=True)
    print("    " + " ".join("%d:%.4f" % (i, v) for i, v in enumerate(resp)), flush=True)
    print("    最小/最大 比 %.3f (接近0=有组完全没被用)" % (min(resp) / max(max(resp), 1e-9)), flush=True)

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
        pred_static=pst, pred_shuffle=psh,
        pred_mean_pose=np.repeat(prep['mean_pose'][None], len(yt), 0))

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维)',
                   arch='AX210 native backbone: 192输入, groups=8 (24通道/组), TCN[192,160,128,96]',
                   from_scratch=True,
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, stride_sec=args.stride_sec,
                   label_mode=args.label_mode, input_norm=args.input_norm,
                   bout_align=args.bout_align, residual=not args.no_residual,
                   params_m=round(n_par / 1e6, 3),
                   n_train=len(ds_tr), n_val=len(ds_va), n_test=len(ds_te),
                   test_real_csi=t_model, test_mean_pose=t_mean,
                   test_static_baseline=t_static, test_paired_shuffle=t_shuf,
                   gain_vs_static=round(gs, 4), gain_vs_mean_pose=round(gm, 4),
                   gain_vs_paired=round(gsh, 4),
                   gate_A_beat_mean_pose=bool(ok_a), gate_B_beat_static=bool(ok_b),
                   gate_B2_beat_paired=bool(ok_b2),
                   group_sensitivity=[round(v, 5) for v in resp],
                   group_sensitivity_min_max_ratio=round(min(resp) / max(max(resp), 1e-9), 4),
                   dispersion_ratio=round(disp / max(disp_t, 1e-9), 4),
                   test_by_action=by_action, best_epoch=best['ep'], val_pck20=best['pck'])
    with open(osp.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n输出 -> %s" % args.out, flush=True)


if __name__ == '__main__':
    main()
