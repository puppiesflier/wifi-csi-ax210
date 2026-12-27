"""AX210 192维 CSI 上微调**官方 upstream WiFlow**, 以静态基线为硬验收门槛。

与上一版的区别 (针对上一版暴露的问题)
----------------------------------------
1. 用**真正的官方 upstream 权重** (D:\\WiFi-CSI\\upstream\\best_pose_model.pth,
   Intel 5300 网卡数据训练的那份), 而不是本项目 ESP32 版重新训练的权重。
2. 标签口径用官方 upstream/utils/metrics.py 的: PCK 归一化基准 kps[2]-kps[12]。
3. **窗口物理跨度**: 官方 540x20 窗口是网卡数据的高频短窗; 本批 20fps,
   20 帧 = 1.0 秒, 动作要 2~4 秒才完成, 一个窗口根本装不下完整动作。
   --window-sec 可调, 训练时按物理秒数切窗而不是固定帧数。
4. **验收门槛 (三条线同时看)**:
     A. 真实 CSI 的 PCK@20 必须 > mean_pose 基线
     B. 真实 CSI 的 PCK@20 必须 > **静态基线 CSI** 的 PCK@20
        (静态基线 = 把窗口内容换成该段的逐子载波时间中位数, 零动作信息;
         若模型读的是静态多径, 换成静态基线分数不会降)
     C. 受试者识别率接近随机 (若很高, 说明在利用位置/身份捷径)
   只有 A+B 同时满足才算"学到了动作"。

用法
----
    python train_wiflow_ax210_v2.py --epochs 60 --out D:\\WiFi-CSI\\results\\wiflow_ax210_v2
"""
import argparse
import collections
import csv
import json
import os
import os.path as osp
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from wiflow_official import AX210WiFlowOfficial, load_official_weights

DATA = r"D:\WiFi-CSI\cv_csi\tata"
ACTION_CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "left_lift": "左抬手", "left_turn": "左转身",
    "lie": "躺下", "right_lift": "右抬手", "right_turn": "右转身",
    "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
}
AX210_DIM = 192
VIS_THR = 0.5
MAX_GAP = 0.5
SEED = 42
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def valid_mask(y, vis, thr=VIS_THR):
    return (vis >= thr) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)


def canonicalize_pose(y, vis, thr=VIS_THR):
    """身体相对目标: MidHip -> (0.3,0.3), |kps[2]-kps[12]| -> 0.218。

    官方 PCK 归一化基准就是 kps[2]-kps[12], 归一化后该尺度恒为 0.218,
    PCK@20 阈值 = 0.0436, 与官方口径完全一致。
    """
    mask = valid_mask(y, vis, thr)
    scale_ref = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (scale_ref > .05)
    scale = np.where(anchors, .218 / np.maximum(scale_ref, .05), 1.0).astype('float32')
    normalized = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return normalized, mask & anchors[:, None], anchors


def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    """姿态运动量定位动作区间 (与 motion_event_audit.py 同一思路)。

    上一版的教训: tata 的切段是 9 秒大段, 实际动作只占 3~15%,
    不做筛选则 85% 的训练窗口标签写着"蹲下"而画面里是站立。
    """
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    sm = np.convolve(s, np.ones(10) / 10, mode='same')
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
            item = dict(action=act, subject=int(fn[0]), file=fn,
                        csi=csi, ts=ts, vis=vis,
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


class SeqDataset(Dataset):
    """按**物理秒数**切窗, 标签为窗口末帧。"""

    def __init__(self, records, prep, window_sec, stride_sec, bout_align, mode="real",
                 input_norm="train_channel_zscore", label_mode="last"):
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

    def __len__(self):
        return len(self.samples)

    def labels(self):
        """与 __getitem__ 完全一致的标签与掩码 (评估基线时用, 口径不能差)。"""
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
        real = r['log'][start:end + 1]
        if self.mode == "real":
            seg = real
        elif self.mode == "static":
            # 反事实1: 把窗口内容换成该段的静态多径基线 (零动作动态)。
            # 注意归一化仍用**真实窗口**的统计量, 否则整段常数会被 winsor
            # 归零, 变成喂全零的分布外输入, 对照就失去意义。
            seg = np.tile(r['baseline'], (end - start + 1, 1))
        elif self.mode == "shuffle":
            # 反事实2: 保留窗口内每帧的边际分布, 只打乱时间顺序。
            # 若模型用的是**时间动态**, 打乱后性能应大幅下降。
            seg = real[rng.permutation(len(real))]
        else:
            raise ValueError(self.mode)

        seg = (seg - self.prep_mean) / self.prep_std
        if self.input_norm == "winsor":
            # 逐窗口逐子载波再归一化 (抹掉窗口内的静态多径基线)。
            # 快速探针显示: 只有这个模式能明显超过静态基线对照。
            mu = real.mean(axis=1, keepdims=True)
            sd = np.maximum(real.std(axis=1, keepdims=True), .01)
            seg = (seg - mu) / sd

        if self.label_mode == "mean":
            # 标签 = 窗口内姿态的平均。
            # 理由: 官方 backbone 末端是 AdaptiveAvgPool2d((15,1)), 在时间维
            # 池化, 所以它**天然输出窗口平均姿态**。官方数据窗口约 20ms,
            # 平均无害; 本批 20fps, 2 秒窗口 = 40 帧, 平均会把姿态抹平,
            # 标签用末帧则与架构输出天然错位 (实测最佳匹配帧在窗口中点)。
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


def fit_preprocessing(records):
    x = np.concatenate([r['log'] for r in records])
    y = np.concatenate([r['kps'] for r in records])
    m = np.concatenate([r['label_mask'] for r in records])
    pose = (np.where(m[..., None], y, 0).sum(0) / np.maximum(m.sum(0)[:, None], 1)).astype('float32')
    return dict(csi_mean=x.mean(axis=0).astype('float32'),
                csi_std=np.maximum(x.std(axis=0), .01).astype('float32'),
                mean_pose=pose)


def mean_pose_for_mode(records, mode, window_sec, stride_sec, bout_align):
    """与标签口径一致的 mean_pose 基线 (标签=窗口平均时, 基线也要按窗口平均算)。"""
    if mode == "last":
        y = np.concatenate([r['kps'] for r in records])
        m = np.concatenate([r['label_mask'] for r in records])
        return (np.where(m[..., None], y, 0).sum(0) /
                np.maximum(m.sum(0)[:, None], 1)).astype('float32')
    # mean: 用 SeqDataset 的 labels() 口径
    tmp = SeqDataset(records, dict(csi_mean=np.zeros(192, np.float32),
                                   csi_std=np.ones(192, np.float32),
                                   mean_pose=np.zeros((15, 2), np.float32)),
                     window_sec, stride_sec, bout_align, label_mode="mean")
    ys, ms = tmp.labels()
    out = np.zeros((15, 2), np.float32)
    for i in range(15):
        good = ms[:, i]
        if good.any():
            out[i] = ys[good][:, i].mean(axis=0)
    return out


# ----------------------------------------------------------------------
# 指标 (官方 upstream/utils/metrics.py 口径: 基准 kps[2]-kps[12])
# ----------------------------------------------------------------------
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


def subject_probe(X, Y, S):
    """受试者识别率 (LOSO): 高说明在利用位置/身份捷径。

    注意: test 集只有一个受试者, 不能用它做 LOSO。这里用训练集的受试者
    (1 和 2) 做留一, 探针特征用模型预测本身 —— 若模型输出里带着受试者
    身份信息, 受试者识别率会显著高于随机。
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    if len(set(S.tolist())) < 2:
        return float("nan")
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    accs = []
    for s in sorted(set(S.tolist())):
        tr, te = S != s, S == s
        if len(set(S[te])) < 2 or len(set(S[tr])) < 2:
            continue
        rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
        rf.fit(Xs[tr], S[tr])
        accs.append(rf.score(Xs[te], S[te]))
    return float(np.mean(accs)) if accs else float("nan")


def activation_sensitivity(model, ds):
    """backbone 对输入的敏感度。

    诊断"模型失聪": 若 TCN 激活在"真实输入"与"静态基线输入"下几乎相同
    (相对差接近 0), 说明 backbone 输出与输入无关, 再高的 PCK 也是虚的。
    """
    ri, start, end = ds.samples[0]
    r = ds.records[ri]
    real = r['log'][start:end + 1]
    static = np.tile(r['baseline'], (end - start + 1, 1))

    def prep_in(seg):
        s = (seg - np.asarray(ds.prep_mean)) / np.asarray(ds.prep_std)
        if ds.input_norm == "winsor":
            mu = real.mean(axis=1, keepdims=True)
            sd = np.maximum(real.std(axis=1, keepdims=True), .01)
            s = (s - mu) / sd
        return torch.tensor(s.T.copy()[None], dtype=torch.float32)

    with torch.no_grad():
        h1 = model.backbone.tcn(model.adapter(prep_in(real)))
        h2 = model.backbone.tcn(model.adapter(prep_in(static)))
        o1 = model(prep_in(real)).numpy()[0]
        o2 = model(prep_in(static)).numpy()[0]
    diff = float(np.linalg.norm(h1.numpy() - h2.numpy()))
    scale = float(np.linalg.norm(h1.numpy()))
    return dict(tcn_rel_diff=round(diff / max(scale, 1e-9), 4),
                output_diff=round(float(np.linalg.norm(o1 - o2)), 5))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=r"D:\WiFi-CSI\results\wiflow_ax210_v2")
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--adapter-lr', type=float, default=1e-3)
    ap.add_argument('--backbone-lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--window-sec', type=float, default=2.0)
    ap.add_argument('--stride-sec', type=float, default=0.25)
    ap.add_argument('--bout-align', action='store_true')
    ap.add_argument('--residual', action='store_true',
                    help='输出 mean_pose + delta (残差基线)')
    ap.add_argument('--no-residual', action='store_true')
    ap.add_argument('--input-norm', default='train_channel_zscore',
                    choices=['train_channel_zscore', 'winsor'],
                    help='train_channel_zscore = 训练集逐通道 zscore (与官方 train_esp32.py 一致); '
                         'winsor = 逐窗口再归一化, 会让冻结 BN 的 running stats 失配')
    ap.add_argument('--bn-mode', default='frozen', choices=['frozen', 'train'],
                    help='frozen = 冻结官方 BN running stats (与 train_esp32.py 一致)')
    ap.add_argument('--label-mode', default='mean', choices=['last', 'mean'],
                    help='mean = 标签用窗口内姿态平均 (与 backbone 末端时间池化对齐)')
    args = ap.parse_args()

    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)

    records = load_records(args.data)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    print("=" * 78)
    print("AX210 192维 -> 官方 upstream WiFlow (Intel5300 权重, 严格加载)")
    print("=" * 78)
    print("划分(方案B): train=受试者1+2 | val=受试者1部分 | test=受试者3")
    print("记录: train %d / val %d / test %d" % (len(train_recs), len(val_recs), len(test_recs)))
    print("窗口: %.2f 秒 (stride %.2f 秒) | bout 对齐: %s | 残差基线: %s"
          % (args.window_sec, args.stride_sec, args.bout_align,
             not args.no_residual))

    prep = fit_preprocessing(train_recs)
    # mean_pose 基线必须与标签口径一致
    prep['mean_pose'] = mean_pose_for_mode(train_recs, args.label_mode,
                                           args.window_sec, args.stride_sec, args.bout_align)
    ds_tr = SeqDataset(train_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                       input_norm=args.input_norm, label_mode=args.label_mode)
    ds_va = SeqDataset(val_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                       input_norm=args.input_norm, label_mode=args.label_mode)
    ds_te = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec, args.bout_align,
                       input_norm=args.input_norm, label_mode=args.label_mode)
    print("窗口数: train %d / val %d / test %d" % (len(ds_tr), len(ds_va), len(ds_te)))
    if not ds_tr.samples:
        raise SystemExit("没有可用窗口")
    print("窗口实际帧数: %d (%.2f fps)" % (
        ds_tr.samples[0][2] - ds_tr.samples[0][1] + 1, train_recs[0]['fps']))

    model = AX210WiFlowOfficial(dropout=args.dropout,
                                 residual=not args.no_residual,
                                 mean_pose=prep['mean_pose'])
    rep = load_official_weights(model.backbone)
    print("官方 upstream 权重: %d 张量, missing=%s, unexpected=%s"
          % (rep['tensors'], rep['missing_keys'], rep['unexpected_keys']))

    opt = torch.optim.AdamW([
        dict(params=model.adapter.parameters(), lr=args.adapter_lr),
        dict(params=model.backbone.parameters(), lr=args.backbone_lr),
    ], weight_decay=1e-4)
    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    # ---- 三条基线 (val 上) ----
    yv, mv = ds_va.labels()
    val_mean_pose = metric_summary(np.repeat(prep['mean_pose'][None], len(yv), 0), yv, mv)
    ds_va_static = SeqDataset(val_recs, prep, args.window_sec, args.stride_sec,
                               args.bout_align, mode="static", input_norm=args.input_norm,
                               label_mode=args.label_mode)
    ps, ys, ms = predict(model, ds_va_static)
    val_static = metric_summary(ps, ys, ms)
    print("\n--- val 基线 ---")
    print("mean_pose 基线   PCK@20 %.4f  MPJPE %.4f" % (val_mean_pose['pck20'], val_mean_pose['mpjpe']))
    print("静态基线CSI      PCK@20 %.4f  MPJPE %.4f  (零动作信息, 门槛)"
          % (val_static['pck20'], val_static['mpjpe']))

    best = dict(pck=-1.0, mpjpe=1e9, ep=0, state=None)
    history = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for p in model.backbone.parameters():
            p.requires_grad_(ep > args.warmup)
        if ep <= args.warmup:
            model.backbone.eval()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                if args.bn_mode == 'frozen':
                    m.eval()
                else:
                    m.train()
        tot, cnt = 0.0, 0
        for x, y, mask, _ in loader:
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()); cnt += 1
        line = dict(epoch=ep, train_loss=tot / max(cnt, 1))
        pv, yv2, mv2 = predict(model, ds_va)
        met = metric_summary(pv, yv2, mv2)
        line.update(val_pck20=met['pck20'], val_mpjpe=met['mpjpe'])
        # 门槛: 必须同时赢过 mean_pose 和静态基线
        if met['pck20'] is not None and \
           met['pck20'] > val_mean_pose['pck20'] and \
           met['pck20'] > val_static['pck20']:
            if met['pck20'] > best['pck']:
                best = dict(pck=met['pck20'], mpjpe=met['mpjpe'], ep=ep,
                            state={k: v.clone() for k, v in model.state_dict().items()})
        history.append(line)
        if ep % 5 == 0 or ep == 1:
            print("ep %2d loss %.4f val pck20 %.4f mpjpe %.4f (%.0fs)"
                  % (ep, line['train_loss'], met['pck20'] or 0, met['mpjpe'] or 0,
                     time.time() - t0), flush=True)

    if best['state'] is not None:
        model.load_state_dict(best['state'])
        print("采纳 epoch %d (同时赢过两条基线): val pck20 %.4f" % (best['ep'], best['pck']))
    else:
        print("[warn] 无 epoch 同时赢过两条基线, 使用最后一轮权重")

    torch.save({'state_dict': model.state_dict(), 'preprocessing': prep,
                'action_cn': ACTION_CN, 'ax210_dim': AX210_DIM,
                'window_sec': args.window_sec, 'stride_sec': args.stride_sec,
                'bout_align': args.bout_align, 'residual': not args.no_residual,
                'official_ckpt': rep['source'], 'best_epoch': best['ep'],
                'scheme': 'B'}, osp.join(args.out, 'best_pose_model.pth'))

    # ---- test 全面评估 (三条线) ----
    print("\n" + "=" * 78)
    print("TEST 验收 (受试者3)")
    print("=" * 78)
    pt, yt, mt = predict(model, ds_te)
    test_model = metric_summary(pt, yt, mt)
    test_mean = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    ds_te_static = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec,
                               args.bout_align, mode="static", input_norm=args.input_norm,
                               label_mode=args.label_mode)
    ds_te_shuf = SeqDataset(test_recs, prep, args.window_sec, args.stride_sec,
                             args.bout_align, mode="shuffle", input_norm=args.input_norm,
                             label_mode=args.label_mode)
    ps, ys, ms = predict(model, ds_te_static)
    test_static = metric_summary(ps, ys, ms)
    psh, ysh, msh = predict(model, ds_te_shuf)
    test_shuffle = metric_summary(psh, ysh, msh)

    print("  A. 真实 CSI        PCK@20 %.4f  MPJPE %.4f" % (test_model['pck20'], test_model['mpjpe']))
    print("     mean_pose 基线   PCK@20 %.4f  MPJPE %.4f" % (test_mean['pck20'], test_mean['mpjpe']))
    print("  B. 静态基线 CSI    PCK@20 %.4f  MPJPE %.4f  <- 反事实1: 零动作动态" % (test_static['pck20'], test_static['mpjpe']))
    print("  B2.时间打乱 CSI    PCK@20 %.4f  MPJPE %.4f  <- 反事实2: 保留边际分布, 打乱时间顺序" % (test_shuffle['pck20'], test_shuffle['mpjpe']))
    gain_static = test_model['pck20'] - test_static['pck20']
    gain_mean = test_model['pck20'] - test_mean['pck20']
    gain_shuf = test_model['pck20'] - test_shuffle['pck20']
    print("     增益: vs 静态基线 %+.4f | vs mean_pose %+.4f | vs 时间打乱 %+.4f"
          % (gain_static, gain_mean, gain_shuf))
    ok_static = gain_static > 0.02
    ok_mean = gain_mean > 0.02
    ok_shuf = gain_shuf > 0.02
    print("     门槛A(超过mean_pose): %s | 门槛B(超过静态基线): %s | 门槛B2(超过时间打乱): %s"
          % ("PASS" if ok_mean else "FAIL", "PASS" if ok_static else "FAIL",
             "PASS" if ok_shuf else "FAIL"))

    # 动作信号探针: 逐动作类间可分性
    acts = np.array([ds_te.records[ri]['action'] for ri, _, _ in ds_te.samples])
    subjs = np.array([ds_te.records[ri]['subject'] for ri, _, _ in ds_te.samples])
    # 身份泄漏探针必须在**训练集**上做 (test 只有受试者3, 无法 LOSO)
    ptr, _, _ = predict(model, ds_tr)
    tr_subj = np.array([ds_tr.records[ri]['subject'] for ri, _, _ in ds_tr.samples])
    subj_acc = subject_probe(ptr.reshape(len(ptr), -1), np.zeros(len(ptr)), tr_subj)
    sens = activation_sensitivity(model, ds_te)
    print("\n  backbone 敏感度: TCN 激活相对差 %.4f (接近0=模型失聪) | 输出差 %.5f"
          % (sens['tcn_rel_diff'], sens['output_diff']), flush=True)

    by_action = {}
    for a in sorted(set(acts.tolist())):
        idx = np.flatnonzero(acts == a)
        by_action[a] = metric_summary(pt[idx], yt[idx], mt[idx])
    with open(osp.join(args.out, 'per_action.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['action', 'action_cn', 'n_windows', 'pck20', 'mpjpe'])
        w.writeheader()
        for a, m in by_action.items():
            w.writerow(dict(action=a, action_cn=ACTION_CN.get(a, a),
                            n_windows=m['n_windows'], pck20=m['pck20'], mpjpe=m['mpjpe']))

    print("\n  逐动作 (真实 CSI):")
    for a, m in by_action.items():
        print("    %-10s 窗口 %3d  PCK@20 %.4f  MPJPE %.4f"
              % (ACTION_CN.get(a, a), m['n_windows'], m['pck20'] or 0, m['mpjpe'] or 0))

    # 预测离散度 (塌缩检测)
    disp = float(pt.std(axis=0).mean())
    disp_true = float(yt.std(axis=0).mean())
    print("\n  预测离散度 %.5f | 真值离散度 %.5f | 比值 %.3f  (过小=塌缩)"
          % (disp, disp_true, disp / max(disp_true, 1e-9)))

    np.savez_compressed(osp.join(args.out, 'preds_test.npz'),
                        pred=pt, Y=yt, mask=mt, src=np.array([ds_te.records[ri]['file'] for ri, _, _ in ds_te.samples]),
                        frame=np.array([en for _, _, en in ds_te.samples]),
                        t=np.array([float(ds_te.records[ri]['ts'][en] - ds_te.records[ri]['ts'][0]) for ri, _, en in ds_te.samples]),
                        action=acts, subject=subjs,
                        Y_abs=np.array([ds_te.records[ri]['original_kps'][en] for ri, _, en in ds_te.samples], np.float32),
                        pred_static=ps, pred_shuffle=psh,
                        pred_mean_pose=np.repeat(prep['mean_pose'][None], len(yt), 0))

    summary = dict(scheme='B', hardware='AX210 网卡 x2 (192维)',
                   official_weights=rep['source'],
                   split='train=受试者1+2, val=受试者1部分, test=受试者3',
                   window_sec=args.window_sec, stride_sec=args.stride_sec,
                   bout_align=args.bout_align, residual=not args.no_residual,
                   n_train=len(ds_tr), n_val=len(ds_va), n_test=len(ds_te),
                   test_real_csi=test_model, test_mean_pose=test_mean,
                   test_static_baseline=test_static, test_shuffle_baseline=test_shuffle,
                   gain_vs_static=round(gain_static, 4), gain_vs_mean_pose=round(gain_mean, 4),
                   gain_vs_shuffle=round(gain_shuf, 4),
                   gate_A_beat_mean_pose=bool(ok_mean), gate_B_beat_static=bool(ok_static),
                   gate_B2_beat_shuffle=bool(ok_shuf),
                   subject_leakage_probe=round(subj_acc, 4),
                   activation_sensitivity=sens,
                   bn_mode=args.bn_mode, input_norm=args.input_norm,
                   subject_leakage_random=round(1.0 / 3, 4),
                   prediction_dispersion=round(disp, 5),
                   gt_dispersion=round(disp_true, 5),
                   dispersion_ratio=round(disp / max(disp_true, 1e-9), 4),
                   test_by_action=by_action,
                   best_epoch=best['ep'], val_pck20=best['pck'])
    with open(osp.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(osp.join(args.out, 'history.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)

    print("\n输出 -> %s" % args.out)
    return summary


if __name__ == '__main__':
    main()
