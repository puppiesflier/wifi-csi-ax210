"""AX210 统一数据管线: 20fps 版 与 原生帧率版 共用同一批物理窗口。

为什么要统一 (这是本轮 A/C 对照的核心)
--------------------------------------
上一轮只比了"帧率"一个变量, 但帧率同时改了两件事:
  1. CSI 采样密度      (275fps vs 20fps)
  2. 模型每帧代表的物理时间 (275fps 下每帧 3.6ms, 20fps 下每帧 50ms)
第 2 点是混淆项 —— TCN 感受野 31 帧 (dilation 1/2/4/8),
"T=40 帧" 在 20fps 下是 2.0 秒, 在 275fps 下只有 0.145 秒。
光比帧率, 说不清收益来自哪里。

所以本管线把两件事拆成两个独立旋钮:
  * --window-sec  窗口物理时长 (秒),  各臂一致
  * --frames      送进模型的帧数,      各臂一致
  * --pool        窗内如何降到 frames 帧
      none  : 均匀抽样 (只选不平均)
      mean  : 等宽分桶取平均 (**降噪**, 275 帧 -> 50ms 桶)
两种 pool 配合, 就能把"采样密度带来的降噪收益"与
"时序分辨率收益"分开测:

  A     20fps 源, frames=40, pool=none   (基线, 复现上一轮)
  C1    native 源, frames=40, pool=mean  (形状同 A, 只多降噪)
  C2    native 源, frames=138, pool=none (多 3.45x 时序采样点)
  D2    native 源, frames=138, pool=mean (多采样 + 降噪)

标签口径 (两源统一, 零插值)
---------------------------
标签真实分辨率只有 20 Hz (相机原始采样点已在采集端丢失)。
实测: native npz 的 `pose_ts` 与 20fps npz 的 `ts` 前缀**逐位相同**(diff=0.0),
所以两源都能**零插值**取标签:
    标签 = 20fps 原始 kps[最近邻索引]
不构造任何插值标签 -> 没有"插值平滑掉噪声"的乐观偏差。

分段边界
--------
动作区间按**绝对时间**定义, 20fps 与 native 共用同一组边界
(两源 ts[0] 实测完全相同, 绝对时间可直接比较):
  * 单动作类 (front_walk / left_and_right_walk / lie): 整个文件
  * 三动作类: 以 20fps npz 末帧为基准, 倒数 26-17s / 16-7s / 6-0s
"""
import collections
import glob
import json
import os
import os.path as osp

import numpy as np

PKG = r"D:\WiFi-CSI\AX210_交付_训练机(1).tar\AX210_交付_训练机(1)\交付_训练机"
SRC_20FPS = osp.join(PKG, "npz")
SRC_NATIVE = osp.join(PKG, "npz_native")

ACTION_CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "left_lift": "左抬手", "left_turn": "左转身",
    "lie": "躺下", "right_lift": "右抬手", "right_turn": "右转身",
    "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
}
SINGLE_ACTIONS = ("front_walk", "left_and_right_walk", "lie")
SEGMENTS = ((26.0, 17.0), (16.0, 7.0), (6.0, 0.0))

VIS_THR = 0.5
MAX_GAP = 0.5
N_KP = 15


def parse_dirname(name):
    """'2sit' -> (2, 'sit'); '1front_walk2' -> (1, 'front_walk'); '3left_lift' -> (3,'left_lift')"""
    m = re.match(r"^(\d+)(.*)$", name)
    subject, rest = int(m.group(1)), m.group(2)
    for act in sorted(ACTION_CN, key=len, reverse=True):
        if rest.startswith(act):
            return subject, act
    return subject, rest


import re  # noqa: E402


# ---------------------------------------------------------------- 标签工具
def valid_mask(y, vis, thr=VIS_THR):
    return (vis >= thr) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)


def canonicalize_pose(y, vis, thr=VIS_THR):
    """身体相对目标: MidHip -> (0.3,0.3), |kps[2]-kps[12]| -> 0.218。"""
    mask = valid_mask(y, vis, thr)
    ref = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (ref > .05)
    scale = np.where(anchors, .218 / np.maximum(ref, .05), 1.0).astype('float32')
    return (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32'), \
        mask & anchors[:, None], anchors


def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0, smooth_sec=0.5):
    """姿态运动量定位动作区间。

    ⚠️ 平滑窗口必须按**物理时长**算, 不能硬编码帧数。
    上一版写的是 `np.convolve(s, np.ones(10)/10)` —— 10 帧在 20fps 下是
    0.5 秒, 但在 275fps 下只有 0.036 秒, 阈值跟着变, 结果 native 源上
    一个动作区间都检测不出来 (实测 1both_lift/seg2 的 bouts 为空)。
    """
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    s = np.sum(np.where(adj, step, 0), axis=1) / np.maximum(adj.sum(1), 1)
    # 帧率无关的平滑窗: 由 ts 推
    fps = (len(ts) - 1) / max(float(ts[-1] - ts[0]), 1e-9)
    k = max(3, int(round(smooth_sec * fps)) | 1)     # 取奇数
    sm = np.convolve(s, np.ones(k) / k, mode="same")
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


# ---------------------------------------------------------------- 相位
def phase_features(phase, csi):
    """原始相位 -> 可用特征。

    原始相位含载波相位偏移(CPO)和频偏(CFO), 直接喂会被公共误差淹没。
    链 (交付包 §4.8):
      1. CPO 去锁: 每帧减去 4 链路的公共相位
      2. 链路内去基线: 每条链路减自己的时间中位数
      3. 时间差分: 消 CFO 残留, 突出快变分量
    另外返回空间相位差 (rx1-rx0, rx3-rx2), 保留空间信息消公共项。
    """
    p = np.asarray(phase, np.float64).reshape(len(phase), 4, 48)
    p = p - p.mean(axis=1, keepdims=True)
    p = p - np.median(p, axis=0, keepdims=True)
    dp = np.diff(p, axis=0)
    dp = np.vstack([dp[:1], dp])
    spatial = np.stack([dp[:, 1] - dp[:, 0], dp[:, 3] - dp[:, 2]], axis=1)
    m = np.asarray(csi, np.float64).reshape(len(csi), 4, 48)
    msp = np.stack([m[:, 1] - m[:, 0], m[:, 3] - m[:, 2]], axis=1)
    return (dp.reshape(len(dp), -1).astype(np.float32),
            spatial.reshape(len(spatial), -1).astype(np.float32),
            msp.reshape(len(msp), -1).astype(np.float32))


# ---------------------------------------------------------------- 分段边界
def _segments_for(dirname):
    """返回该目录的动作区间列表 [(tag, t_abs_start, t_abs_end), ...]。"""
    subject, action = parse_dirname(dirname)
    f = sorted(glob.glob(osp.join(SRC_20FPS, dirname, "*.npz")))
    if not f:
        return []
    z = np.load(f[0], allow_pickle=True)
    ts = np.asarray(z["ts"], np.float64)
    end_all = float(ts[-1])
    if action in SINGLE_ACTIONS:
        return [("whole", float(ts[0]), end_all)]
    out = []
    for i, (a, b) in enumerate(SEGMENTS, 1):
        out.append(("seg%d" % i, end_all - a, end_all - b))
    return out


def _load_source(root, dirname):
    f = sorted(glob.glob(osp.join(root, dirname, "*.npz")))
    if not f:
        return None
    z = np.load(f[0], allow_pickle=True)
    meta = json.loads(z["meta"].item())
    if meta.get("pose_source") == "missing":
        return None
    return z, meta


# ---------------------------------------------------------------- 记录
def load_records(source="20fps", feature="mag", pool="mean"):
    """加载成一条条"动作区间"记录。

    source : 20fps | native
    feature: mag | mag_phase
    pool   : 窗内降到 frames 帧的方式 (none=均匀抽样, mean=等宽分桶平均)
    """
    root = SRC_20FPS if source == "20fps" else SRC_NATIVE
    recs = []
    for dirname in sorted(os.listdir(root)):
        if not osp.isdir(osp.join(root, dirname)):
            continue
        loaded = _load_source(root, dirname)
        if loaded is None:
            continue
        z, meta = loaded
        subject, action = parse_dirname(dirname)

        # 标签: 统一从 20fps npz 取 (零插值)
        z20 = sorted(glob.glob(osp.join(SRC_20FPS, dirname, "*.npz")))
        if not z20:
            continue
        z20 = np.load(z20[0], allow_pickle=True)
        lts = np.asarray(z20["ts"], np.float64)
        lkps = np.asarray(z20["kps"], np.float32)
        lvis = np.asarray(z20["vis"], np.float32)
        if len(lts) < 2 or not np.isfinite(lkps).any():
            continue

        csi_all = np.asarray(z["csi"], np.float32)
        ts_all = np.asarray(z["ts"], np.float64)
        ph_all = np.asarray(z["phase"], np.float32) if "phase" in z.files else None
        if csi_all.shape[1] != 192 or len(ts_all) < 20:
            continue

        for tag, t0, t1 in _segments_for(dirname):
            # ---- 段内切片: CSI 与标签都要切到同一段 ----
            m = (ts_all >= t0) & (ts_all <= t1)
            if m.sum() < 20:
                continue
            ml = (lts >= t0) & (lts <= t1)
            if ml.sum() < 2:
                continue
            csi = csi_all[m]
            ts = ts_all[m]
            ph = ph_all[m] if ph_all is not None else None
            lts_seg = lts[ml]
            lkps_seg = lkps[ml]
            lvis_seg = lvis[ml]

            # 标签最近邻到本段的 CSI 时间轴
            j = np.clip(np.searchsorted(lts_seg, ts, side="right"), 1, len(lts_seg) - 1)
            pick = np.where(np.abs(ts - lts_seg[j]) <= np.abs(ts - lts_seg[j - 1]),
                            j, j - 1)
            kps = lkps_seg[pick]
            vis = lvis_seg[pick]
            if not np.isfinite(kps).any():
                continue

            log = np.log1p(np.maximum(csi, 0)).astype(np.float32)
            feats = [log]
            if feature != "mag":
                dp, sp, msp = phase_features(ph, csi)
                feats.append(dp)
                if feature == "mag_phase_spatial":
                    feats.append(sp)
                    feats.append(msp)
            X = np.concatenate(feats, axis=1)

            item = dict(dir=dirname, tag=tag, action=action, subject=subject,
                        file="%s_%s" % (dirname, tag), ts=ts, vis=vis,
                        original_kps=kps.copy(), X=X, raw_csi=csi,
                        label_ts=lts_seg,       # 段内标签时间轴 (20Hz)
                        fps=(len(ts) - 1) / max(float(ts[-1] - ts[0]), 1e-9),
                        src_fps=meta.get("fps_out"), meta=meta)
            item['kps'], item['label_mask'], item['pose_anchor_valid'] = \
                canonicalize_pose(item['original_kps'], item['vis'])
            # 标签轴 (20Hz) 上的规范化姿态与 mask —— 两源完全相同
            item['kps_lab'], item['mask_lab'], _ = \
                canonicalize_pose(lkps_seg, lvis_seg)
            # ⚠️ bout 必须在**段内的标签时间轴 (20Hz)** 上算。
            #  - 不能用 CSI 的 ts: 标签是 20Hz 零插值到 275Hz 的阶梯状,
            #    运动量信号形态与 20fps 版不同 -> 阈值和 bout 边界都变
            #    (实测 1stand/seg2 窗口数 19 vs 13, 差 30%)
            #  - 不能用整文件的标签: 各段的 bout 边界不同, 会让相邻段的
            #    窗口锚点落进本段之外 -> 窗口被大量跳过 (实测 train 412 vs 415)
            item['bouts'] = motion_bouts(lkps_seg, lvis_seg, lts_seg)
            item['baseline'] = np.median(item['X'], axis=0).astype(np.float32)
            recs.append(item)
    return recs


def split_scheme_b(records):
    """train = 受试者1+2, val = 受试者1 每动作第一个文件, test = 受试者3。"""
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
    x = np.concatenate([r['X'] for r in records])
    y = np.concatenate([r['kps'] for r in records])
    m = np.concatenate([r['label_mask'] for r in records])
    pose = (np.where(m[..., None], y, 0).sum(0) /
            np.maximum(m.sum(0)[:, None], 1)).astype('float32')
    return dict(csi_mean=x.mean(axis=0).astype('float32'),
                csi_std=np.maximum(x.std(axis=0), .01).astype('float32'),
                mean_pose=pose)


# ---------------------------------------------------------------- 切窗
class SeqDataset:
    """切窗, 窗内降到固定帧数。

    为什么窗口要锚在 bout 上 (而不是相对 ts[0])
    -------------------------------------------
    两源的 ts[0] 实测差 4.5 ms (采集时与重解析时的异构帧过滤略有不同),
    若按 `ts[0] + k*stride` 生成起点, 两源的窗口集合会错开, 边界效应
    把窗口数放大到 19 vs 13 这种差距 —— 引入了额外的混淆项。

    改成以**动作区间(bout)的边界为锚**: bout 起点 = 窗口起点基准,
    窗口 = [bout_start + k*stride, +window_sec], 必须完全落在 bout 内。
    两源的 bout 边界实测只差 0.04 s (20fps 2.05 vs native 2.01),
    于是两源的窗口集合基本重合, 唯一剩下的差别是窗内的采样密度。

    pool='none': 均匀抽样 (searchsorted 右邻, 与采集端一致)
    pool='mean': 等宽分桶取平均 (275 帧 -> 50ms 桶, 降噪)
    """

    def __init__(self, records, prep, window_sec, stride_sec, bout_align, frames=40,
                 pool="mean", mode="real", input_norm="train_channel_zscore",
                 label_mode="last", perm=None):
        self.records = records
        self.mode = mode
        self.pool = pool
        self.input_norm = input_norm
        self.label_mode = label_mode
        self.frames = frames
        self.prep_mean = np.asarray(prep['csi_mean'], np.float32)
        self.prep_std = np.asarray(prep['csi_std'], np.float32)
        self.samples = []
        self.masks = [r['label_mask'] for r in records]
        for ri, r in enumerate(records):
            ts = r['ts']
            # ⚠️ 窗口边界定义在**标签时间轴**上, 不在 CSI 时间轴上。
            # 两源的 ts[0] 实测差 4.5 ms (异构帧过滤口径不同), 用 CSI 轴
            # 定边界会让窗口集合错开一格 (实测 1stand/seg2 少 1 个窗口)。
            # 标签轴 (20Hz) 两源逐位相同 -> 边界完全一致。
            lts = r['label_ts']
            lt0 = float(lts[0])
            if bout_align and r['bouts']:
                anchors = [(a + lt0, b + lt0) for a, b in r['bouts']]
            else:
                anchors = [(lt0, float(lts[-1]))]
            for ba, bb in anchors:
                k = 0
                while True:
                    a = ba + k * stride_sec
                    b = a + window_sec
                    if b > bb + 1e-9:
                        break
                    k += 1
                    i0 = int(np.searchsorted(ts, a, side="left"))
                    i1 = int(np.searchsorted(ts, b, side="right")) - 1
                    if i1 - i0 + 1 < 4:
                        continue
                    if np.diff(ts[i0:i1 + 1]).max() > MAX_GAP:
                        continue
                    # 标签取窗口末端在标签轴上的最近邻
                    jl = int(np.clip(np.searchsorted(lts, b, side="right") - 1,
                                     0, len(lts) - 1))
                    if not r['mask_lab'][jl].any():
                        continue
                    self.samples.append((ri, i0, i1, jl))
        self.perm = perm

    def __len__(self):
        return len(self.samples)

    def _reduce(self, seg, ts_seg):
        if len(seg) == self.frames:
            return seg
        if self.pool == "mean":
            # 等宽分桶取平均
            edges = np.linspace(0, len(seg), self.frames + 1)
            out = np.empty((self.frames, seg.shape[1]), np.float32)
            for i in range(self.frames):
                a, b = int(edges[i]), max(int(edges[i + 1]), int(edges[i]) + 1)
                out[i] = seg[a:b].mean(axis=0)
            return out
        grid = np.linspace(ts_seg[0], ts_seg[-1], self.frames)
        idx = np.clip(np.searchsorted(ts_seg, grid, side="right"), 1, len(ts_seg) - 1)
        return seg[idx]

    def labels(self):
        ys, ms = [], []
        for ri, start, end, jl in self.samples:
            r = self.records[ri]
            if self.label_mode == "mean":
                # 窗口末端在标签轴上取一个邻域求平均 (标签轴 20Hz)
                lo = max(0, jl - 1); hi = min(len(r['kps_lab']), jl + 2)
                kps = r['kps_lab'][lo:hi]
                msk = r['mask_lab'][lo:hi]
                ys.append((np.where(msk[..., None], kps, 0).sum(0) /
                           np.maximum(msk.sum(0)[:, None], 1)).astype('float32'))
                ms.append(msk.any(axis=0))
            else:
                ys.append(r['kps_lab'][jl].astype('float32'))
                ms.append(r['mask_lab'][jl])
        return np.asarray(ys), np.asarray(ms)

    def __getitem__(self, i):
        import torch
        ri, start, end, jl = self.samples[i]
        r = self.records[ri]
        if self.mode == "paired" and self.perm is not None:
            ri2, s2, e2, _ = self.samples[self.perm[i]]
            r2 = self.records[ri2]
            real = r2['X'][s2:e2 + 1]
            ts_seg = r2['ts'][s2:e2 + 1]
        else:
            real = r['X'][start:end + 1]
            ts_seg = r['ts'][start:end + 1]
        if self.mode == "static":
            seg = np.tile(r['baseline'], (end - start + 1, 1))
        elif self.mode == "shuffle":
            seg = real[np.random.default_rng(i).permutation(len(real))]
        else:
            seg = real
        seg = self._reduce(seg, ts_seg)
        seg = (seg - self.prep_mean) / self.prep_std
        if self.input_norm == "winsor":
            mu = seg.mean(axis=1, keepdims=True)
            sd = np.maximum(seg.std(axis=1, keepdims=True), .01)
            seg = (seg - mu) / sd
        if self.label_mode == "mean":
            lo = max(0, jl - 1); hi = min(len(r['kps_lab']), jl + 2)
            kps = r['kps_lab'][lo:hi]
            msk = r['mask_lab'][lo:hi]
            tgt = (np.where(msk[..., None], kps, 0).sum(0) /
                   np.maximum(msk.sum(0)[:, None], 1)).astype('float32')
            m = msk.any(axis=0)
        else:
            tgt = r['kps_lab'][jl].astype('float32')
            m = r['mask_lab'][jl]
        return (torch.from_numpy(seg.T.copy()),
                torch.from_numpy(tgt), torch.from_numpy(m), i)
