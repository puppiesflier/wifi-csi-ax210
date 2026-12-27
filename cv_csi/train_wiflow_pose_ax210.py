"""AX210 192维 CSI 上微调官方 WiFlow 姿态回归模型, 输出 真值vs预测 骨架对比图。

背景
----
官方 WiFlow backbone 输入固定 540 维 (Intel 5300, 18链路x30子载波)、窗口 20 帧。
本批数据是 PicoScenes 抓的两张 AX210 网卡, 192 维 (2网卡x96), 20fps。
所以:
  * 192 维 -> 540 维 用一个 1x1 卷积适配器 (初始化为线性插值, 与官方
    WiFlowAdapterPoseModel 的 240->540 做法一致)
  * 窗口 20 帧 = 1.0 秒 @20fps, 与官方物理跨度一致

划分 (方案B)
------------
    train = 受试者1 + 受试者2 (受试者1 的一部分文件留作 val)
    val   = 受试者1 的部分文件
    test  = 受试者3 (train/test 受试者互斥, 纯跨人评估)
    test 缺 左抬手/蹲下站起 (采集失败), 这两类无法评估

输出 (D:\\WiFi-CSI\\results\\wiflow_ax210)
-----------------------------------------
    best_pose_model.pth   最优权重 (含适配器 + 预处理参数)
    metrics.json          PCK@20 / MPJPE (总体/逐动作/逐受试者)
    preds_test.npz        测试集逐窗口预测 (pred/Y/mask/src/frame/t/action)
    heldout_group3__<动作>__<文件>_<动作>.npz.png   骨架对比图
    comparison_summary.png                          各类别指标汇总图
"""
import argparse
import collections
import csv
import json
import math
import os
import os.path as osp
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

WIFLOW_CODE = r"D:\WiFi-CSI\晋安\WiFlow第一次采集与训练\wiflow交接包\wiflow\03-模型\code"
sys.path.insert(0, WIFLOW_CODE)

from models.tcn import TemporalBlock            # noqa: E402
from models.convnet import ConvBlock1, AsymmetricConvBlock   # noqa: E402
from models.attention import DualAxialAttention  # noqa: E402

DATA = r"D:\WiFi-CSI\cv_csi\tata"
OUT_ROOT = r"D:\WiFi-CSI\results\wiflow_ax210"
PRETRAINED = r"D:\WiFi-CSI\晋安\WiFlow第一次采集与训练\wiflow交接包\wiflow\03-模型\checkpoints\best_pose_model.pth"

WINDOW = 20          # 官方窗口 20 帧
STRIDE = 5           # 官方 stride=5
VIS_THR = 0.5
MAX_GAP = 0.5
AX210_DIM = 192

KP_NAMES = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow',
            'LWrist', 'MidHip', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle']

# 骨架连接 (与官方 losses/pose_loss.py::PoseLoss.bone_connections 一致)
BONE_CONNECTIONS = [(0, 1), (1, 8), (1, 2), (2, 3), (3, 4),
                    (1, 5), (5, 6), (6, 7), (8, 9), (8, 12),
                    (9, 10), (10, 11), (12, 13), (13, 14)]

ACTION_CN = {
    "bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
    "left_and_right_walk": "左右走", "left_lift": "左抬手", "left_turn": "左转身",
    "lie": "躺下", "right_lift": "右抬手", "right_turn": "右转身",
    "sit": "坐下", "squat": "蹲下站起", "stand": "静止",
}


# ----------------------------------------------------------------------
# 模型: 官方 backbone (严格加载) + 192->540 适配器
# ----------------------------------------------------------------------
class WiFlowPoseModel(nn.Module):
    """与官方 models/pose_model.py 完全一致 (540 输入)。"""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.tcn = TemporalBlock(num_inputs=540, num_channels=[540, 440, 340, 240],
                                 kernel_size=3, dropout=dropout, attention_type='none')
        self.up = ConvBlock1(1, 8)
        self.residual_blocks = nn.ModuleList()
        in_channels = 8
        for out_channels in [8, 16, 32, 64]:
            self.residual_blocks.append(AsymmetricConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.attention = DualAxialAttention(in_planes=64, out_planes=64, groups=8)
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1), nn.BatchNorm2d(2), nn.SiLU(inplace=True))
        self.avg_pool = nn.AdaptiveAvgPool2d((15, 1))

    def forward(self, x):
        x = self.tcn(x)                       # [B,240,20]
        x = x.transpose(1, 2).unsqueeze(1)    # [B,1,20,240]
        x = self.up(x)
        for blk in self.residual_blocks:
            x = blk(x)                        # [B,64,20,15]
        x = x.permute(0, 1, 3, 2)             # [B,64,15,20]
        x = self.attention(x)
        x = self.decoder(x)                   # [B,2,15,20]
        x = self.avg_pool(x).squeeze(-1)      # [B,2,15]
        return x.transpose(1, 2)              # [B,15,2]


class AX210Encoder(nn.Module):
    """为 4链路x48子载波 量身定做的 encoder, 输出官方 decoder 需要的形状。

    动机: 官方 TCN 的 groups=20 与 540 通道是死绑的 (Intel 5300 的
    18链路x30子载波), 而 AX210 是 4链路x48子载波。探针实验证明: 把 192
    维填进那 540 个槽位的任何映射方式 (线性插值/分组重排/零填充),
    官方 backbone 对 AX210 的**逐关节方向一致率都落在随机线**
    (0.41~0.505)。也就是它学到的是 Intel 那 18 条物理链路的映射,
    换硬件就失效。

    所以: encoder 自己学 (192 -> 240, 240 是 20 的倍数, 保留 groups=20
    的分组卷积结构), **decoder 沿用官方的** (DualAxialAttention +
    热力图解码 + 15x20 输出) —— decoder 负责"把空间特征映射成关节
    坐标", 这部分与物理链路无关, 值得迁移。

    结构 (与官方保持一致的形状约定):
        输入 (B,192,20) -> 1D CNN -> (B,240,20)
        -> 转成 (B,1,20,240) -> up -> 4x AsymmetricConvBlock
        -> (B,64,20,15) -> permute -> (B,64,15,20) 交给官方 decoder
    """

    def __init__(self, in_dim=AX210_DIM, dropout=0.3, tcn_channels=(240, 200, 240)):
        super().__init__()
        self.in_dim = in_dim
        # 1D CNN encoder: 最后一层必须输出 240 —— 因为官方 decoder 前的
        # 4x AsymmetricConvBlock 会把这个轴连续 4 次二分 (240->15),
        # 15 正好是关节数。所以 240 是"关节轴"的隐空间宽度。
        chans = [in_dim] + list(tcn_channels)
        layers = []
        for i in range(len(chans) - 1):
            layers += [
                nn.Conv1d(chans[i], chans[i + 1], kernel_size=3, padding=1),
                nn.BatchNorm1d(chans[i + 1]),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout),
            ]
        self.cnn = nn.Sequential(*layers)
        self.up = ConvBlock1(1, 8)
        self.residual_blocks = nn.ModuleList()
        c = 8
        for out_channels in [8, 16, 32, 64]:
            self.residual_blocks.append(AsymmetricConvBlock(c, out_channels))
            c = out_channels
        # 官方 decoder (严格加载预训练权重)
        self.attention = DualAxialAttention(in_planes=64, out_planes=64, groups=8)
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1), nn.BatchNorm2d(2), nn.SiLU(inplace=True))
        self.avg_pool = nn.AdaptiveAvgPool2d((15, 1))

    def features(self, x):
        """返回 decoder 前的空间特征 (B,64,15,20), 供双分支融合。"""
        t = self.cnn(x)                          # (B,240,20)
        t = t.transpose(1, 2).unsqueeze(1)       # (B,1,20,240)
        t = self.up(t)
        for blk in self.residual_blocks:
            t = blk(t)                           # (B,64,20,15)
        return t.permute(0, 1, 3, 2)             # (B,64,15,20)

    def decoder_and_attention(self):
        """返回含 attention/decoder/avg_pool 的模块, 供 backbone_decode 使用。"""
        return self

    def forward(self, x):
        """x: (B, in_dim, 20) -> (B, 15, 2)"""
        t = self.features(x)                     # (B,64,15,20)
        t = self.attention(t)
        t = self.decoder(t)                      # (B,2,15,20)
        t = self.avg_pool(t).squeeze(-1)         # (B,2,15)
        return t.transpose(1, 2)                 # (B,15,2)

    def load_official_decoder(self, path):
        """只加载官方 backbone 的 decoder + attention 部分 (encoder 不用)。"""
        obj = torch.load(path, map_location='cpu', weights_only=True)
        state = obj.get('model_state_dict', obj.get('state_dict', obj))
        sub = {k: v for k, v in state.items()
               if k.startswith('attention.') or k.startswith('decoder.') or
               k.startswith('avg_pool.')}
        missing, unexpected = self.load_state_dict(sub, strict=False)
        loaded = [k for k in sub if k in state]
        return dict(loaded=len(loaded), missing=[k for k in missing
                                                  if not k.startswith('cnn.')
                                                  and not k.startswith('up.')
                                                  and not k.startswith('residual_blocks.')],
                    unexpected=list(unexpected))


class AX210WiFlowPoseModel(nn.Module):
    """192 (AX210) -> 540 适配器 + 官方 backbone。

    residual=True 时输出 backbone_const + delta: 网络只学**相对常数基线的偏移**。

    为什么基线是 backbone_const 而不是 mean_pose:
    官方 backbone 是**绝对姿态预测器**, 预训练标签 = 像素/1000
    (官方 upstream/dataset.py keypoint_scale=1000), 输出量级 ~0.38,
    已经是一个完整姿态而不是零偏移量。
    所以正确写法是把 backbone 自己的常数输出换成我们的 mean_pose:
        out = backbone(x) + (mean_pose - backbone_const)
    而不能写成 backbone(x) + mean_pose —— 那是双重计数,
    实测会让 test PCK@20 从 0.78 掉到 0.0001 (MPJPE 0.57)。
    """

    def __init__(self, dropout=0.3, residual=True, mean_pose=None, in_dim=AX210_DIM,
                 backbone_const=None):
        super().__init__()
        self.in_dim = in_dim
        self.adapter = nn.Conv1d(in_dim, 540, 1)
        self.backbone = WiFlowPoseModel(dropout=dropout)
        self.residual = residual
        if residual:
            base = np.zeros((15, 2), dtype=np.float32) if mean_pose is None \
                else np.asarray(mean_pose, dtype=np.float32)
            self.register_buffer('mean_pose', torch.tensor(base))
            # backbone 在**冻结状态**下的常数输出 (相对 mean_pose 的偏移基点)
            bc = np.zeros((15, 2), dtype=np.float32) if backbone_const is None \
                else np.asarray(backbone_const, dtype=np.float32)
            self.register_buffer('backbone_const', torch.tensor(bc))
        with torch.no_grad():
            self.adapter.weight.zero_(); self.adapter.bias.zero_()
            for dst, pos in enumerate(torch.linspace(0, in_dim - 1, 540)):
                lo = int(pos); hi = min(lo + 1, in_dim - 1); f = float(pos - lo)
                self.adapter.weight[dst, lo, 0] += 1 - f
                self.adapter.weight[dst, hi, 0] += f

    def load_official(self, path):
        obj = torch.load(path, map_location='cpu', weights_only=True)
        state = obj.get('model_state_dict', obj.get('state_dict', obj))
        result = self.backbone.load_state_dict(state, strict=True)
        return dict(tensors=len(state),
                    missing_keys=list(result.missing_keys),
                    unexpected_keys=list(result.unexpected_keys))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.in_dim, WINDOW):
            raise ValueError('expected [B,%d,20], got %s'
                             % (self.in_dim, (tuple(x.shape),)))
        out = self.backbone(self.adapter(x))
        if self.residual:
            out = out + (self.mean_pose - self.backbone_const).unsqueeze(0)
        return out

    # -- 拆出中间特征, 供双分支融合用 --
    def features(self, x):
        """返回 backbone 解码前的空间特征 (B, 64, 15, 20) 与原始输出。"""
        t = self.backbone.tcn(self.adapter(x))          # (B,240,20)
        t = t.transpose(1, 2).unsqueeze(1)             # (B,1,20,240)
        t = self.backbone.up(t)                         # (B,8,20,240)
        for blk in self.backbone.residual_blocks:
            t = blk(t)                                  # (B,64,20,15)
        return t.permute(0, 1, 3, 2)                   # (B,64,15,20)


def backbone_decode(backbone, t):
    """从 (B,15,64,20) 的融合特征走完官方 decoder -> (B,15,2)。

    官方 decoder: DualAxialAttention -> Conv2d -> AdaptiveAvgPool -> (B,15,2)。
    t 进 decoder 前要 permute 回 (B,64,15,20)。
    """
    t = t.permute(0, 2, 1, 3)                        # (B,64,15,20)
    t = backbone.attention(t)
    t = backbone.decoder(t)                          # (B,2,15,20)
    t = backbone.avg_pool(t).squeeze(-1)             # (B,2,15)
    return t.transpose(1, 2)                         # (B,15,2)


class DualBranchPoseModel(nn.Module):
    """双分支: amp 分支 + diff 分支, 各走一套 backbone, 在特征层融合。

    为什么要双分支而不是把 amp/diff 拼成 384 维喂一个 backbone:
    实测拼接后 diff 的动态信息被 amp 淹没 (ampdiff 的 E4 AUROC 只有
    0.253, 而 amp 单独 0.405、diff 单独 0.579)。原因是幅度的方差
    远大于差分, 归一化后仍然是幅度主导。
    分开走两个 backbone, 再融合, 两路能力都能保住。

    融合方式: 逐关节的**门控加权**
        g = sigmoid(W [feat_amp; feat_diff])        # (B,15,1)
        out = g * out_amp + (1-g) * out_diff
    门控让网络自己学"这个关节该信幅度还是该信差分"。

    辅助头 motion_head: 回归"窗口内的姿态运动量"(相对站立参考的平均偏离),
    直接优化动静判别 (E4)。这是多任务, 主任务学"哪个关节往哪动",
    辅助任务学"这一帧动得有多厉害"。
    """

    def __init__(self, dropout=0.3, residual=True, mean_pose=None, in_dim=AX210_DIM,
                 backbone_const=None, with_motion_head=True, arch='adapter',
                 diff_dim=None, with_delta_head=False):
        super().__init__()
        self.in_dim = in_dim
        # 第二路的输入维度 (diff 固定 192 维, 与第一路可能不同)
        self.diff_dim = diff_dim if diff_dim is not None else in_dim
        self.residual = residual
        self.with_motion_head = with_motion_head
        self.with_delta_head = with_delta_head
        self.arch = arch
        if arch == 'native':
            # 双分支都用自建 encoder + 官方 decoder
            self.branch_amp = AX210Encoder(in_dim=in_dim, dropout=dropout)
            self.branch_diff = AX210Encoder(in_dim=self.diff_dim, dropout=dropout)
        else:
            self.branch_amp = AX210WiFlowPoseModel(dropout=dropout, residual=residual,
                                                   mean_pose=mean_pose, in_dim=in_dim,
                                                   backbone_const=backbone_const)
            self.branch_diff = AX210WiFlowPoseModel(dropout=dropout, residual=residual,
                                                    mean_pose=mean_pose,
                                                    in_dim=self.diff_dim,
                                                    backbone_const=backbone_const)
        # 门控: 输入是两个分支的输出 (15*2*2=60 维) + 各自的偏离幅度
        self.gate = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 15))
        if with_motion_head:
            # 辅助头输入: 逐关节相对基线的偏离幅度 (15 维) + 全局统计 (1 维)
            self.motion_head = nn.Sequential(
                nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 1))
        if with_delta_head:
            # E2 显式偏离监督: 从融合特征池化(64维)回归 15x2 的 Δ = 姿态 - 受试者站立参考
            self.delta_head = nn.Sequential(
                nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 30))
        if residual and arch == 'native':
            base = np.zeros((15, 2), dtype=np.float32) if mean_pose is None \
                else np.asarray(mean_pose, dtype=np.float32)
            self.register_buffer('mean_pose', torch.tensor(base))

    def load_official(self, path):
        if self.arch == 'native':
            a = self.branch_amp.load_official_decoder(path)
            b = self.branch_diff.load_official_decoder(path)
            return dict(tensors=a['loaded'], missing_keys=a['missing'],
                        unexpected_keys=[], branches=2)
        a = self.branch_amp.load_official(path)
        b = self.branch_diff.load_official(path)
        return dict(tensors=a['tensors'], missing_keys=a['missing_keys'],
                    unexpected_keys=a['unexpected_keys'], branches=2)

    def forward(self, x_amp, x_diff=None, return_motion=False, return_delta=False):
        """x_amp/x_diff: (B, in_dim, 20)。"""
        if x_diff is None:
            x_diff = x_amp
        fa = self.branch_amp.features(x_amp)          # (B,64,15,20)
        fd = self.branch_diff.features(x_diff)

        # 门控: 让网络自己学"这个关节该信幅度还是该信差分"
        # 门控输入 = 两个分支各自的输出 (15*2*2=60 维)
        oa = self.branch_amp(x_amp)                   # (B,15,2)
        od = self.branch_diff(x_diff)                 # (B,15,2)
        g = torch.sigmoid(self.gate(torch.cat(
            [oa.reshape(len(oa), -1), od.reshape(len(od), -1)], -1)))   # (B,15)
        # 在特征层按门控加权融合
        # fa/fd: (B,64,15,20) -> 通道维加权: g (B,15) -> (B,1,15,1)
        gw = g[:, None, :, None]
        f = gw * fa + (1 - gw) * fd
        dec = (self.branch_amp.decoder_and_attention()
               if self.arch == 'native' else self.branch_amp.backbone)
        t = backbone_decode(dec, f.permute(0, 2, 1, 3))
        out = t                                       # (B,15,2)
        if self.residual:
            if self.arch == 'native':
                out = out + self.mean_pose.unsqueeze(0)
            else:
                out = out + (self.branch_amp.mean_pose -
                             self.branch_amp.backbone_const).unsqueeze(0)
        motion = None
        if return_motion and self.with_motion_head:
            # 每关节相对常数基线的偏离幅度 (15) + 全局均值 (1)
            base = (self.mean_pose if self.arch == 'native'
                    else self.branch_amp.mean_pose)
            dev = out - base.unsqueeze(0)
            per_joint = dev.abs().mean(-1)                 # (B,15)
            glob = per_joint.mean(-1, keepdim=True)        # (B,1)
            motion = self.motion_head(
                torch.cat([per_joint, glob], -1)).squeeze(-1)
        delta = None
        if return_delta and self.with_delta_head:
            delta = self.delta_head(f.mean(dim=(2, 3))).reshape(len(out), 15, 2)
        if return_motion or return_delta:
            res = [out]
            if return_motion:
                res.append(motion)
            if return_delta:
                res.append(delta)
            return tuple(res)
        return out


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def valid_mask(y, vis, thr=VIS_THR):
    return (vis >= thr) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)


def canonicalize_pose(y, vis, thr=VIS_THR):
    """身体相对目标: MidHip 移到 (0.3,0.3), RShoulder--MidHip 长度归一到 0.218。

    动机: 三个受试者在画面里的站位差别很大 (x 中心 0.669 / 0.374 / 0.532),
    绝对位置是**个体采集场景**而非动作属性。模型学绝对位置会在换人时全军覆没
    (实测: 绝对坐标下 PCK@20 = 10.1%, 比"只猜平均姿态"的 41.7% 还差)。
    归一化后 PCK 阈值 0.2*0.218 = 0.0436 与官方口径一致。

    可见性在变换**之前**检查, 保证缺失的 (0,0) 标签仍被掩掉。
    """
    mask = valid_mask(y, vis, thr)
    torso = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (torso > .05)
    scale = np.where(anchors, .218 / np.maximum(torso, .05), 1.0).astype('float32')
    normalized = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return normalized, mask & anchors[:, None], anchors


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
            item = {k: np.asarray(z[k]) for k in ('csi', 'ts', 'kps', 'vis')}
            n = len(item['ts'])
            if item['csi'].shape != (n, AX210_DIM) or item['kps'].shape != (n, 15, 2):
                continue
            if not all(np.isfinite(item[k]).all() for k in item):
                continue
            if np.any(np.diff(item['ts']) <= 0):
                continue
            item.update(action=act, subject=int(fn[0]), file=fn,
                        path=osp.join(d, fn))
            # 身体相对目标 (去掉个体站位/体型)
            item['original_kps'] = item['kps'].copy()
            item['kps'], item['label_mask'], item['pose_anchor_valid'] = \
                canonicalize_pose(item['kps'], item['vis'])
            recs.append(item)
    return recs


def make_feature(csi, feat, norm='none', n_links=4):
    """(T,192) 原始 CSI -> (T,D) 输入特征。

    feat:
      amp      log1p(幅度), 逐通道 zscore        (原版口径)
      diff     幅度时间差分, 逐通道 zscore
      diffabs  幅度时间差分的绝对值
      ampdiff  log1p(幅度) 与差分拼接 (2*192 维)
      scvar    子载波间方差 (每链路 1 维 -> 4 维)
      ampscvar log1p(幅度) 与子载波方差拼接 (192+4 维)

    为什么要有 diff: 晋安 probe_cls_results.json 的 12 类跨被试实测
    (三重判据: 准确率>多数类基线、>静态基线、>洗牌对照):
        diff/win=3.0    44.0%  vs 基线15.4% 洗牌26.7%  有效
        diff/win=2.0    40.2%  vs 基线19.4% 洗牌17.1%  有效
        winsor/win=3.0  25.9%  vs 基线19.4% 洗牌26.5%  无效
    => 原始幅值特征过不了洗牌对照 (学到的是信道指纹不是动作),
       只有时间差分能学到真实动作信息。物理原因: 幅值里绝大部分是
       静态多径结构, 差分把静态分量消掉只留人体遮挡引起的变化。

    为什么要有 scvar: 子载波间方差是**空间维**的观测量, 与时间差分互补。
    做法 (来自 github.com/hhjh79933-sketch/wifi_csi 的 ESP32 跌倒检测):
        A = 幅度; A' = A / mean(A)   (AGC 归一化, 去掉接收增益)
        var = mean((A'_i - 1)^2)     (同帧内子载波互相比较)
    物理意义: 人体静止 -> 多径稳定 -> 各子载波幅度一致 -> 方差小;
    人体动 -> 各子载波受遮挡程度不同 -> 方差大。与动作快慢无关,
    所以对慢动作 (弯腰/躺下) 比时间差分更敏感。
    按物理链路分组算 (AX210 = 4 链路 x 48 tone), 每链路一个标量。

    norm:
      none     不做额外归一化 (只有后面的全局 zscore)
      perlink  每条链路单独 L2 归一化 (借鉴 csi-pose 的做法)
    """
    csi = np.asarray(csi, dtype=np.float64)
    if norm == 'perlink':
        csi = per_link_l2(csi, n_links)
    if feat == 'amp':
        return np.log1p(np.maximum(csi, 0)).astype('float32')
    if feat in ('diff', 'diffabs'):
        d = np.diff(csi, axis=0, prepend=csi[:1])
        if feat == 'diffabs':
            d = np.abs(d)
        return d.astype('float32')
    if feat == 'ampdiff':
        a = np.log1p(np.maximum(csi, 0))
        d = np.diff(csi, axis=0, prepend=csi[:1])
        return np.concatenate([a, d], axis=1).astype('float32')
    if feat in ('scvar', 'ampscvar'):
        v = subcarrier_variance(csi)
        if feat == 'scvar':
            return v.astype('float32')
        a = np.log1p(np.maximum(csi, 0))
        return np.concatenate([a, v], axis=1).astype('float32')
    raise ValueError(feat)


def per_link_l2(csi, n_links=4):
    """每条链路单独 L2 归一化: X^(i) = X^(i) / ||X^(i)||_2 (逐帧逐链路)。

    AX210 = 4 链路 x 48 tone。归一化后每条链路的模长恒为 1,
    只剩**链路间的相对形状**, 个体/硬件的增益差异被完全消掉。
    动机: AX210 的 4 条链路增益差别巨大 (实测链路0 平均幅度 167,
    链路3 只有 26.6, 差 6 倍), 而且这是每张卡/每个天线的固定差异,
    不是人体动作引起的。不做归一化的话链路3 的信噪比被链路0 淹没。
    """
    csi = np.asarray(csi, dtype=np.float64)
    per = csi.shape[1] // n_links
    out = np.empty_like(csi)
    for i in range(n_links):
        seg = csi[:, i * per:(i + 1) * per]
        n = np.linalg.norm(seg, axis=1, keepdims=True)
        out[:, i * per:(i + 1) * per] = seg / np.where(n > 1e-12, n, 1.0)
    return out


def subcarrier_variance(csi, n_links=4):
    """(T,192) 幅度 -> (T, n_links) 每链路的子载波间方差。

    每链路: A' = A / mean(A) (去 AGC), var = mean((A'-1)^2)。
    """
    csi = np.asarray(csi, dtype=np.float64)
    t, d = csi.shape
    per = d // n_links
    out = np.empty((t, n_links), dtype=np.float64)
    for i in range(n_links):
        a = csi[:, i * per:(i + 1) * per]
        a = a / np.maximum(a.mean(1, keepdims=True), 1e-9)
        out[:, i] = ((a - 1.0) ** 2).mean(1)
    return out


def fit_preprocessing(records, feat='amp', norm='none'):
    x = np.concatenate([make_feature(r['csi'], feat, norm) for r in records])
    # mean_pose 基线: 只猜训练集平均姿态
    y = np.concatenate([r['kps'] for r in records])
    m = np.concatenate([r.get('label_mask', valid_mask(r['kps'], r['vis']))
                        for r in records])
    pose = (np.where(m[..., None], y, 0).sum(0) / m.sum(0)[:, None]).astype('float32')
    out = dict(csi_mean=x.mean(axis=0).astype('float32'),
               csi_std=np.maximum(x.std(axis=0), .01).astype('float32'),
               mean_pose=pose, feat=feat, norm=norm)
    # 双分支时第二路固定用 diff, 需要**独立的**预处理参数
    if feat != 'diff':
        x2 = np.concatenate([make_feature(r['csi'], 'diff', norm) for r in records])
        out['prep_diff'] = dict(
            csi_mean=x2.mean(axis=0).astype('float32'),
            csi_std=np.maximum(x2.std(axis=0), .01).astype('float32'))
    else:
        out['prep_diff'] = dict(csi_mean=out['csi_mean'], csi_std=out['csi_std'])
    return out


def motion_bouts(kps, vis, ts, min_len=0.4, merge_gap=2.0):
    """用姿态运动量定位动作区间 (与划分校验、motion_event_audit.py 同一思路)。

    注意: 阈值是**每文件自适应**的 (分位数), 所以纯静止文件也会切出
    50~90% 的"动作段" (实测 stand 文件段内位移仅 0.003 = 相机噪声)。
    跨被试的绝对速度阈值也不可行 (被试1 的 stand p95=0.386,
    被试2 的 stand p95=0.066, 差 6 倍)。所以这里只做**相对**切段,
    用于挑出"这个文件里哪几帧在动", 不用于判定动/静。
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


def standing_ref_poses(records):
    """每个受试者的**站立参考姿态** (canonical 坐标下逐关节中位数)。

    为什么需要: tata 的动作文件是"9 秒里只有 2~7 秒在动", 其余是站立。
    所以常数基线 (只猜平均姿态) 在 test 上就有 PCK@20 = 0.87 ——
    指标被站立帧主导, 分不出模型有没有学到动作。
    用"各自受试者的站立参考"作原点, 才能问:
    模型预测的**偏离量**是否跟上了真值的偏离量。
    """
    by_subj = collections.defaultdict(list)
    for r in records:
        if r['action'] == 'stand':
            by_subj[r['subject']].append(r)
    out = {}
    for s, rs in by_subj.items():
        y = np.concatenate([x['kps'] for x in rs])
        out[s] = np.median(y, axis=0).astype('float32')
    return out


# ----------------------------------------------------------------------
# 姿态语义指标 (关节角口径)
# ----------------------------------------------------------------------
# 为什么需要: E4(动静 AUROC) 衡量的是**动作识别** ("此刻在做什么"),
# 但毕设的定位是**姿态复原** ("这个人大概是什么姿态")。用户明确指出:
#   "模型学到的是这个文件/这个人大概是什么姿态, 而不是此刻在做什么动作。
#    老师要的就是这个, 模型就是得学'这个人大概是什么姿态'"
# 实测也证实了这一点 (跨动作均值散布 0.0195 < 同动作内散布 0.0264),
# 所以主指标必须换成**姿态语义**口径。
#
# 关节角: 姿态的内部描述, 与平移/尺度无关, 且人能直接理解。
#   肘/膝屈曲、肩抬举、髋张开 (四点构成的角度)
#   躯干倾角、肩线倾角、髋线倾角 (2D 朝向)
ANGLE_TRIPLES = [
    ('R肘屈曲', 2, 3, 4), ('L肘屈曲', 5, 6, 7),
    ('R膝屈曲', 9, 10, 11), ('L膝屈曲', 12, 13, 14),
    ('R肩抬举', 1, 2, 3), ('L肩抬举', 1, 5, 6),
    ('R髋张开', 8, 9, 10), ('L髋张开', 8, 12, 13),
]
ORIENT_DEFS = [
    ('躯干倾角', 1, 8, 'vert'), ('肩线倾角', 2, 5, 'horiz'),
    ('髋线倾角', 9, 12, 'horiz'),
]


def joint_angles(pose, mask):
    """(N,15,2) -> (angles, valid), 角度单位=度, 无效处 nan。"""
    n = len(pose)
    ang = np.full((n, len(ANGLE_TRIPLES) + len(ORIENT_DEFS)), np.nan)
    ok = np.zeros((n, len(ANGLE_TRIPLES) + len(ORIENT_DEFS)), bool)
    for k, (_, a, b, c) in enumerate(ANGLE_TRIPLES):
        v1 = pose[:, a] - pose[:, b]
        v2 = pose[:, c] - pose[:, b]
        n1 = np.linalg.norm(v1, axis=-1)
        n2 = np.linalg.norm(v2, axis=-1)
        good = mask[:, a] & mask[:, b] & mask[:, c] & (n1 > 1e-6) & (n2 > 1e-6)
        cos = (v1 * v2).sum(-1) / np.maximum(n1 * n2, 1e-12)
        ang[:, k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ok[:, k] = good
    off = len(ANGLE_TRIPLES)
    for j, (_, a, b, axis) in enumerate(ORIENT_DEFS):
        v = pose[:, b] - pose[:, a]
        ok[:, off + j] = mask[:, a] & mask[:, b]
        if axis == 'horiz':
            ang[:, off + j] = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        else:
            ang[:, off + j] = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))
    ang[~ok] = np.nan
    return ang, ok


def angle_error(pred_ang, ok_pred, true_ang, ok_true, extra_mask=None):
    """关节角误差 (度)。角度是环形量, 差值要 wrap 到 [-180,180]。"""
    good = ok_pred & ok_true & np.isfinite(pred_ang) & np.isfinite(true_ang)
    if extra_mask is not None:
        good = good & extra_mask
    if good.sum() == 0:
        return float('nan'), 0
    d = pred_ang[good] - true_ang[good]
    d = (d + 180.0) % 360.0 - 180.0
    return float(np.abs(d).mean()), int(good.sum())


def pose_semantics_metrics(pred, y, mask, mean_pose, subject=None,
                            action_labels=None, src=None, frame=None,
                            ref_poses=None, ang_thr=5.0):
    """姿态语义指标 —— 毕设定位对应的口径。

    返回:
      angle_err         关节角平均误差 (度), **只在活跃角度上算**, 越小越好
      angle_err_base    同口径的基线 (猜训练集平均姿态), <1 倍表示胜过基线
      angle_ratio       angle_err / angle_err_base
      angle_err_all     全部角度上的误差 (含静止帧, 参考用)
      dyn_ratio         输出的帧间变化 / 真值的帧间变化
                       ~0   => 输出几乎是常数 (只学到"这个人大概什么姿态")
                       ~1   => 输出跟上了逐帧变化
      act_spread        跨动作的输出均值散布 (越小 => 越"姿态化"而非"动作化")
      within_spread     同动作内的输出散布 (噪声水平)
      spread_ratio      act_spread / within_spread, <1 => 姿态主导

    为什么要"只在活跃角度上算":
        动作文件里 70~85% 的帧是站立, 站立时所有角度都等于站立姿态的角,
        "猜平均姿态"在这些帧上几乎全对。所以**全部角度**的角误差被静止帧
        主导 —— 这跟 bug 2 (PCK@20 被站立帧主导) 是同一个坑, 不能重犯。
        活跃角度 = 该角度相对**站立姿态**的角度变化 > ang_thr 度。
    """
    pa, pok = joint_angles(pred, mask)
    ta, tok = joint_angles(y, mask)
    ae_all, n_ang = angle_error(pa, pok, ta, tok)

    # 活跃角度的掩码: 相对站立姿态的角度变化 > ang_thr
    active = np.ones_like(pok, bool)
    if ref_poses is not None and subject is not None:
        ref = np.stack([ref_poses[int(s)] for s in subject])
        sa, sok = joint_angles(ref, np.ones((len(ref), 15), bool))
        dang = np.abs((ta - sa + 180.0) % 360.0 - 180.0)
        active = (dang > ang_thr) & tok & sok
    ae_act, n_act = angle_error(pa, pok, ta, tok, extra_mask=active)

    # 基线: "直接猜训练集平均姿态"的角误差 —— 即 angle_error(mean_pose, 真值)。
    # 注意不能用 angle_error(预测, mean_pose), 那是另一个量 (预测有多偏离平均姿态),
    # 与"猜平均姿态能有多准"无关。
    mp_ang, mp_ok = joint_angles(
        np.repeat(np.asarray(mean_pose)[None], len(pred), 0),
        np.ones((len(pred), 15), bool))
    ab_all, _ = angle_error(mp_ang, mp_ok, ta, tok)
    ab_act, _ = angle_error(mp_ang, mp_ok, ta, tok, extra_mask=active)

    out = dict(angle_err=ae_act, n_angles=n_act, angle_err_all=ae_all,
               angle_err_base=ab_act, angle_err_base_all=ab_all,
               angle_ratio=((ae_act / ab_act)
                            if ab_act and ab_act == ab_act and ab_act > 0
                            else None))

    if src is not None and len(src):
        dp, dt_ = [], []
        for f in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == f)
            if frame is not None:
                idx = idx[np.argsort(frame[idx])]
            if len(idx) < 4:
                continue
            dp.append(np.linalg.norm(np.diff(pred[idx], axis=0), axis=-1).mean())
            dt_.append(np.linalg.norm(np.diff(y[idx], axis=0), axis=-1).mean())
        out['dyn_ratio'] = (float(np.mean(dp) / max(np.mean(dt_), 1e-9))
                            if dp else float('nan'))
        within = []
        for f in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == f)
            if len(idx) < 2:
                continue
            within.append(np.linalg.norm(pred[idx] - pred[idx].mean(0),
                                         axis=-1).mean())
        out['within_spread'] = float(np.mean(within)) if within else float('nan')

    if action_labels is not None and len(set(action_labels.tolist())) > 1:
        means = {a: pred[action_labels == a].mean(0)
                 for a in sorted(set(action_labels.tolist()))}
        am = np.stack(list(means.values()))
        out['act_spread'] = float(
            np.linalg.norm(am - am.mean(0), axis=-1).mean())
        if out.get('within_spread') and out['within_spread'] == out['within_spread']:
            out['spread_ratio'] = out['act_spread'] / out['within_spread']
    return out


def self_calib_ref(pred, subject, action_labels, ref_poses=None):
    """自校准原点: 模型自己在该受试者**静止时**的输出均值。

    为什么需要 (本轮实测的决定性发现):
    模型输出带一个**人级常数偏置** b_S (同一受试者的各 stand 文件之间,
    输出距离只有 0.0030, 但输出到真值站立姿态的距离是 0.0352)。
    用真值站立姿态当原点算 E4 时:
        静止窗: |pred - ref_true| ≈ |b|            -> 大
        动作窗: 模型向中心收缩, |pred - ref_true| ≈ |b| - 偏离 -> 小
        => 打分"动作 < 静止", AUROC < 0.5 (实测 0.137, 比随机还差)
    用模型自己的输出当原点:
        dP = pred - (out_stand + ref_true) = 真值偏离, 偏置被完全抵消
        => E4 从 0.137 升到 0.897

    部署时完全合法: 开机让受试者站定几秒做标定, 不用任何真值标签。
    """
    ref = {}
    for s in sorted(set(np.asarray(subject).tolist())):
        sel = (np.asarray(subject) == s) & (np.asarray(action_labels) == 'stand')
        if sel.sum():
            ref[int(s)] = pred[sel].mean(0)
    return ref


def action_separability(pred, action, src, subject=None, ridge=10.0):
    """输出姿态的**动作可分性** (岭回归 + 留一文件交叉验证)。

    为什么需要这个指标:
        它回答"模型输出的姿态里有没有区分不同动作的信息",
        且有一个**干净的基线**: "猜训练集平均姿态"的可分性 = 0.000 (完全随机)。
        所以任何显著高于 0 的值都说明模型不是只会猜平均姿态。
        (实测 native_ampdiff = 0.443, 甚至高于真值上限 0.388 ——
         因为模型输出比真值更平滑, 噪声更少)

    与真值同口径对照时才能解读 (散布比、动态比这类指标都是如此)。
    """
    X = np.asarray(pred).reshape(len(pred), -1)
    Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    Xs = np.c_[Xs, np.ones(len(Xs))]
    acts = sorted(set(np.asarray(action).tolist()))
    if len(acts) < 2:
        return float('nan'), 1.0
    y = np.array([acts.index(a) for a in action])
    correct = n = 0
    for f in sorted(set(np.asarray(src).tolist())):
        te = (src == f)
        tr = ~te
        if te.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        Y = np.eye(len(acts))[y[tr]]
        try:
            W = np.linalg.solve(Xs[tr].T @ Xs[tr] + ridge * np.eye(Xs.shape[1]),
                                Xs[tr].T @ Y)
        except np.linalg.LinAlgError:
            continue
        correct += int((Xs[te] @ W).argmax(1).__eq__(y[te]).sum())
        n += int(te.sum())
    top = np.bincount(y).max() / len(y)
    return (correct / n if n else float('nan')), float(max(top, 1 - top))


def variance_decomposition(pred, action, subject, src):
    """把输出方差拆成 人 / 动作|人 / 文件|动作人 / 帧|文件 四层。

    用来判断模型输出的**结构**是否与真值相似:
        若"动作|人"占比与真值相当 => 模型学到了动作级信息
        若"帧|文件"占比与真值相当 => 模型跟上了逐帧动态
    """
    total = np.asarray(pred).reshape(len(pred), -1).var(0).sum()
    if total <= 0:
        return {}
    pm = pred.copy()
    for s in np.unique(subject):
        sel = subject == s
        pm[sel] = pm[sel] - pm[sel].mean(0)
    v_person = total - pm.reshape(len(pm), -1).var(0).sum()
    rm = pm.copy()
    for s in np.unique(subject):
        for a in np.unique(action[subject == s]):
            sel = (subject == s) & (action == a)
            rm[sel] = rm[sel] - rm[sel].mean(0)
    v_action = pm.reshape(len(pm), -1).var(0).sum() - rm.reshape(len(rm), -1).var(0).sum()
    qm = rm.copy()
    for f in np.unique(src):
        sel = (src == f)
        qm[sel] = qm[sel] - qm[sel].mean(0)
    v_file = rm.reshape(len(rm), -1).var(0).sum() - qm.reshape(len(qm), -1).var(0).sum()
    v_frame = qm.reshape(len(qm), -1).var(0).sum()
    return dict(var_total=float(total),
                var_person=float(v_person / total),
                var_action=float(v_action / total),
                var_file=float(v_file / total),
                var_frame=float(v_frame / total))


def excursion_metrics(pred, y, mask, ref_poses, subject, action_labels=None,
                      thr=.2 * .218, calib_ref=None):
    """「偏离站立参考」的跟踪指标 —— 判断模型是否真的跟上了姿态变化。

    定义 (逐关节):  真值偏离 dT = y - ref_S,  预测偏离 dP = pred - ref_S
      E1 幅度比     mean|dP| / mean|dT|      1.0 = 幅度匹配
      E2 方向余弦   cos(dP, dT)              >0 = 方向对
      E3 活跃关节 PCK  只在真值偏离 > thr 的关节上算 PCK@20 (真正在动的关节)
      E4 动静 AUROC  用 |dP| 区分动作窗/静止窗   >0.5 = 分得出动静

    calib_ref: {受试者: 自校准原点}, 给了就用它替代 ref_poses 做**预测侧**原点
        (真值侧仍用 ref_poses)。这样能把"人级常数偏置"从 dP 里消掉。
    """
    out = {}
    if ref_poses is None or subject is None:
        return out
    ref = np.stack([ref_poses[int(s)] for s in subject])       # [N,15,2]
    # 预测侧原点: 自校准优先, 否则用真值站立参考
    if calib_ref:
        origin = np.stack([calib_ref[int(s)] if int(s) in calib_ref
                           else ref_poses[int(s)] for s in subject])
    else:
        origin = ref
    dP = pred - origin
    dT = y - ref
    ap = np.linalg.norm(dP, axis=-1)
    at = np.linalg.norm(dT, axis=-1)

    active = (at > thr) & mask                                  # 真正在动的关节
    if active.sum() > 0:
        out['amp_ratio'] = float(ap[active].mean() / max(at[active].mean(), 1e-12))
        num = (dP * dT).sum(-1)
        den = np.linalg.norm(dP, axis=-1) * np.linalg.norm(dT, axis=-1)
        cos = np.where(den > 1e-9, num / np.maximum(den, 1e-12), np.nan)
        csel = cos[active]
        csel = csel[np.isfinite(csel)]
        out['dir_cos'] = float(np.median(csel)) if csel.size else float('nan')
        # 只在活跃关节上算 PCK
        dist = np.linalg.norm(pred - y, axis=-1)
        out['pck20_active'] = float((dist[active] <= thr).mean())
        out['mpjpe_active'] = float(dist[active].mean())
        out['n_active_joints'] = int(active.sum())

    # 动静判别: 动作窗 vs 静止窗 (用文件标签), 打分 = 偏离站立参考的幅度
    lab = (np.asarray(action_labels) != 'stand') if action_labels is not None else None
    if lab is not None and lab.sum() > 0 and (~lab).sum() > 0:
        score = ap.sum(1)
        pos, neg = score[lab], score[~lab]
        cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        out['auroc'] = float(cnt / (len(pos) * len(neg)))
        out['amp_ratio_motion'] = float(pos.mean() / max(neg.mean(), 1e-12))
    return out


class SeqDataset(Dataset):
    """双分支数据集: 同时提供 amp 特征与 diff 特征两路输入。

    dual=False 时只提供一路 (单分支模型用), 此时 x_diff 返回 None。
    """

    def __init__(self, records, prep, stride=STRIDE, motion_only=False, dual=False,
                 min_excursion=None, ref_poses=None):
        """min_excursion: 窗口末帧姿态相对**站立参考**的最小平均偏离量。

        为什么需要这个选项 (实测诊断出来的根因):
        动作文件里 70~85% 的帧是站立, 训练时模型要花大量容量去拟合
        "站立时的姿态" —— 而站立帧上"关节往哪动"的方向是纯噪声
        (实测 amp_perlink 的 E2(全部) = -0.173, 但只统计活跃关节的
        E2(活跃) = 0.903, 差值全是站立帧贡献的)。
        把静止帧从训练里剔掉, 模型就能把容量用在真正有信息的帧上。

        ref_poses: {受试者: 站立参考姿态}, 由 standing_ref_poses() 给出。
        """
        self.records = records
        self.samples = []
        self.dual = dual
        feat = prep.get('feat', 'amp')
        norm = prep.get('norm', 'none')
        self.x = [make_feature(r['csi'], feat, norm) for r in records]
        if dual:
            # 第二路固定用 diff (时间差分), 与第一路构成互补
            self.x2 = [make_feature(r['csi'], 'diff', norm) for r in records]
        else:
            self.x2 = None
        self.masks = [r.get('label_mask', valid_mask(r['kps'], r['vis']))
                      for r in records]
        self.bouts = [motion_bouts(r['original_kps'], r['vis'], r['ts'])
                      if motion_only else None for r in records]
        for ri, r in enumerate(records):
            bouts = self.bouts[ri]
            rf = ref_poses.get(r['subject']) if ref_poses else None
            for start in range(0, len(r['ts']) - WINDOW + 1, stride):
                end = start + WINDOW - 1
                if np.diff(r['ts'][start:end + 1]).max() > MAX_GAP:
                    continue
                if not self.masks[ri][end].any():
                    continue
                if bouts is not None:
                    # 窗口必须整段落在某个动作区间内 (允许 0.15s 余量)
                    t_end = float(r['ts'][end] - r['ts'][0])
                    t_start = float(r['ts'][start] - r['ts'][0])
                    if not any(a - .15 <= t_start and t_end <= b + .15
                               for a, b in bouts):
                        continue
                if min_excursion is not None and rf is not None:
                    exc = float(np.linalg.norm(r['kps'][end] - rf, axis=-1).mean())
                    if exc < min_excursion:
                        continue
                self.samples.append((ri, start, end))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ri, start, end = self.samples[i]
        r = self.records[ri]
        seg = self.x[ri][start:end + 1]
        seg = (seg - self.prep_mean) / self.prep_std
        x1 = torch.from_numpy(seg.T.copy())
        if self.x2 is None:
            return (x1,
                    torch.from_numpy(r['kps'][end].astype('float32')),
                    torch.from_numpy(self.masks[ri][end]), i)
        seg2 = self.x2[ri][start:end + 1]
        seg2 = (seg2 - self.prep2_mean) / self.prep2_std
        return (x1, torch.from_numpy(seg2.T.copy()),
                torch.from_numpy(r['kps'][end].astype('float32')),
                torch.from_numpy(self.masks[ri][end]), i)

    def attach(self, prep):
        self.prep_mean = np.asarray(prep['csi_mean'], dtype=np.float32)
        self.prep_std = np.asarray(prep['csi_std'], dtype=np.float32)
        if self.x2 is not None:
            p2 = prep.get('prep_diff')
            if p2 is None:
                # 没单独提供就用主预处理 (维度可能不同, 需注意)
                p2 = prep
            self.prep2_mean = np.asarray(p2['csi_mean'], dtype=np.float32)
            self.prep2_std = np.asarray(p2['csi_std'], dtype=np.float32)

    def describe(self):
        return dict(windows=len(self), segments=len(self.records),
                    sources=sorted(set(r['file'] for r in self.records)))


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def metric_summary(pred, y, mask):
    """PCK@20 阈值 = 0.2 * 躯干长度 (官方口径)。"""
    distance = np.linalg.norm(pred - y, axis=-1)
    scale = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    eligible = mask[:, 2] & mask[:, 12] & (scale > .05)
    pck_mask = mask & eligible[:, None]
    kp_count = int(mask.sum())
    pck_count = int(pck_mask.sum())
    correct = (distance <= .2 * scale[:, None]) & pck_mask
    return dict(n_windows=int(len(y)), valid_keypoints=kp_count,
                pck20=float(correct.sum() / pck_count) if pck_count else None,
                mpjpe=float(distance[mask].mean()) if kp_count else None)


# --- 躺姿鲁棒的 PCK 分母 (借鉴 github.com/sel00000/csi-pose) ---
CORE_JOINTS = (2, 5, 8, 11, 9, 12, 0)     # 双肩/双髋/双膝/鼻
LYING_AR = 0.8                              # 核心框 高/宽 < 0.8 判为躺姿
UPRIGHT_AR = 1.2                            # >= 1.2 判为直立 (用于标定 kappa)


def frame_geometry(y, mask_row):
    """单帧几何: (torso, core_diag, aspect_ratio, n_core)。"""
    torso = np.nan
    if mask_row[2] and mask_row[12]:
        torso = float(np.linalg.norm(y[2] - y[12]))
    pts = [y[j] for j in CORE_JOINTS if mask_row[j]]
    if len(pts) < 3:
        return torso, np.nan, np.nan, len(pts)
    p = np.asarray(pts)
    w = float(p[:, 0].max() - p[:, 0].min())
    h = float(p[:, 1].max() - p[:, 1].min())
    aspect = h / w if w > 1e-9 else np.inf
    return torso, float(np.hypot(w, h)), aspect, len(pts)


def calibrate_kappa(y, mask, standing_mask=None):
    """标定 kappa = median(torso / core_diag)。

    借鉴 csi-pose: 躺姿下躯干在画面上被压缩, 用 max(torso, kappa*diag)
    兜底, kappa 只从**直立帧**取, 避免用躺姿帧自举。

    standing_mask: 标记哪些帧是直立的 (None 则用 AR 阈值猜)。

    为什么必须显式传入直立帧, 不能靠 AR 阈值猜:
    实测我们的相机坐标系里**站立帧的 AR = 4.3** (三个受试者分别
    4.441 / 4.279 / 4.290), 而 csi-pose 的阈值是 AR>=1.2 —— 直接抄
    会把大量躺姿中间帧也当成直立, kappa 被标高, 躺姿分母失效。
    """
    ratios = []
    for i in range(len(y)):
        torso, core, ar, n = frame_geometry(y[i], mask[i])
        if n < 3 or not np.isfinite(torso) or core <= 0:
            continue
        if standing_mask is not None:
            if not standing_mask[i]:
                continue
        elif not (np.isfinite(ar) and ar >= UPRIGHT_AR):
            continue
        ratios.append(torso / core)
    return float(np.median(ratios)) if ratios else 0.5


def pck_denominator(y, mask, kappa, ar_ref=None, ar_ratio=0.5):
    """逐帧的 PCK 分母 D_f + 躺姿标记。

    D_f = 1[躺姿] * max(torso, kappa*core_diag) + 1[站立] * torso

    躺姿判定: **相对**站立 AR 的比值, 不是绝对阈值。
    实测我们的相机坐标系站立 AR = 4.3 (csi-pose 用 1.2, 坐标系不同),
    判据是 ar < ar_ratio * ar_ref (ar_ratio=0.5 即"比站立扁一半以上")。
    ar_ref=None 时退回绝对阈值 (仅供对照)。

    为什么需要: 躺下时躯干在画面上被压缩, 用 0.2*torso 做阈值会过严
    —— 实测"躺下"这一类的 PCK 只有 0.38, 而其它动作 0.85~0.98。
    """
    n = len(y)
    den = np.full(n, np.nan)
    lying = np.zeros(n, bool)
    for i in range(n):
        torso, core, ar, n_core = frame_geometry(y[i], mask[i])
        if ar_ref is not None:
            is_lying = bool(n_core >= 3 and np.isfinite(ar)
                            and ar < ar_ratio * ar_ref)
        else:
            is_lying = bool(n_core >= 3 and np.isfinite(ar) and ar < LYING_AR)
        lying[i] = is_lying
        if is_lying and np.isfinite(core):
            den[i] = np.nanmax([torso if np.isfinite(torso) else 0.0, kappa * core])
        else:
            den[i] = torso
    return den, lying


def standing_frame_mask(records, ar_ref=None, tol=0.6):
    """标出每个文件里哪些帧是**站立**的 (用 stand 文件做模板)。

    为什么不能靠 AR 阈值猜: 实测我们的相机坐标系站立帧 AR = 4.3
    (csi-pose 用的是 1.2, 坐标系不同)。而且"躺下"文件里只有 16%
    的帧是躺姿, 其余是站立和过渡 —— 用模板匹配比用几何阈值准。

    做法: 先算出每个受试者的站立 AR 中位数 (来自 stand 文件), 再按
    "AR 与站立 AR 接近" 判为站立帧。
    """
    per_subj = collections.defaultdict(list)
    for r in records:
        if r['action'] != 'stand':
            continue
        k, v = r['original_kps'], r['vis']
        for i in range(len(k)):
            pts = [k[i, j] for j in CORE_JOINTS if v[i, j] >= .5]
            if len(pts) < 3:
                continue
            p = np.asarray(pts)
            w = p[:, 0].max() - p[:, 0].min()
            h = p[:, 1].max() - p[:, 1].min()
            if w > 1e-6:
                per_subj[r['subject']].append(h / w)
    if ar_ref is None:
        ar_ref = {s: float(np.median(v)) for s, v in per_subj.items()}
    out = {}
    for r in records:
        k, v = r['original_kps'], r['vis']
        ref = ar_ref.get(r['subject'])
        flags = np.zeros(len(k), bool)
        if ref is None:
            continue
        for i in range(len(k)):
            pts = [k[i, j] for j in CORE_JOINTS if v[i, j] >= .5]
            if len(pts) < 3:
                continue
            p = np.asarray(pts)
            w = p[:, 0].max() - p[:, 0].min()
            h = p[:, 1].max() - p[:, 1].min()
            if w > 1e-6 and abs(h / w - ref) <= tol * ref:
                flags[i] = True
        out[(r['subject'], r['file'])] = flags
    return out, ar_ref


def metric_summary_robust(pred, y, mask, kappa, ar_ref=None, ar_ratio=0.5,
                           subject=None, ar_ref_by_subj=None):
    """躺姿鲁棒口径的 PCK/MPJPE, 并单独报躺姿子集。

    与 metric_summary 并排输出, 便于对照新旧口径。
    ar_ref_by_subj: {受试者: 站立 AR}, 测试集跨被试时逐帧取各自受试者的参考。
    """
    distance = np.linalg.norm(pred - y, axis=-1)
    if ar_ref is None and ar_ref_by_subj is not None and subject is not None:
        # 逐帧用各自受试者的站立 AR
        n = len(y)
        den = np.full(n, np.nan)
        lying = np.zeros(n, bool)
        for i in range(n):
            ref = ar_ref_by_subj.get(int(subject[i]))
            torso, core, ar, n_core = frame_geometry(y[i], mask[i])
            is_lying = bool(n_core >= 3 and np.isfinite(ar) and ref is not None
                            and ar < ar_ratio * ref)
            lying[i] = is_lying
            if is_lying and np.isfinite(core):
                den[i] = np.nanmax([torso if np.isfinite(torso) else 0.0,
                                    kappa * core])
            else:
                den[i] = torso
    else:
        den, lying = pck_denominator(y, mask, kappa, ar_ref=ar_ref,
                                     ar_ratio=ar_ratio)
    ok = np.isfinite(den) & (den > 0) & mask.any(axis=1)
    use = mask & ok[:, None]
    n_use = int(use.sum())
    if n_use == 0:
        return dict(pck20=None, mpjpe=None, n_eval=0, n_lying=0,
                    pck20_lying=None, pck20_standing=None)
    hits = (distance <= .2 * den[:, None]) & use
    out = dict(pck20=float(hits.sum() / n_use),
               mpjpe=float(distance[use].mean()),
               n_eval=int(ok.sum()), n_lying=int((lying & ok).sum()),
               pck20_lying=None, pck20_standing=None)
    if out['n_lying'] > 0:
        use_l = use & lying[:, None]
        out['pck20_lying'] = float(hits[use_l].mean()) if use_l.any() else None
    if out['n_eval'] - out['n_lying'] > 0:
        use_s = use & (~lying)[:, None]
        out['pck20_standing'] = float(hits[use_s].mean()) if use_s.any() else None
    return out


def window_features(ds, prep):
    """把数据集压成 (N, D) 的窗口级特征 (给 kNN 基线用)。

    取窗口内**逐维均值 + 标准差** (192 维 -> 384 维), 比只用均值更能
    区分"幅度变了"和"幅度抖动"。双分支数据集时把两路特征拼起来。
    """
    feats = []
    for ri, start, end in ds.samples:
        seg = ds.x[ri][start:end + 1]
        seg = (seg - prep['csi_mean']) / prep['csi_std']
        parts = [seg.mean(0), seg.std(0)]
        if getattr(ds, 'x2', None) is not None:
            s2 = ds.x2[ri][start:end + 1]
            s2 = (s2 - ds.prep2_mean) / ds.prep2_std
            parts += [s2.mean(0), s2.std(0)]
        feats.append(np.concatenate(parts))
    return np.stack(feats).astype('float32')


def knn_baseline(xtr, ytr, mtr, xte, k=5):
    """kNN 姿态基线: 找特征空间里最近的 k 个训练窗口, 预测它们的姿态均值。

    借鉴 csi-pose 的 baselines: 它同时报 mean_pose / knn_centroid / knn_pose,
    并取其中最好者当 "gate_baseline" —— 模型必须赢过这个门槛才算学到了东西。
    单靠 mean_pose 一个基线不够: mean_pose 只反映**总体平均**,
    kNN 能反映**特征空间里局部最像的样本**有多准, 是更严格的对照。

    xtr/xte: (N, D) 已标准化的特征 (窗口内展平或取均值)
    ytr/mtr: (N, 15, 2) 真值姿态 / 有效掩码

    距离用 ||a-b||^2 = |a|^2 + |b|^2 - 2a·b 算, 否则 (N_te, N_tr, D) 的
    中间数组会吃掉几百 MB。
    """
    xtr = np.asarray(xtr, dtype=np.float32)
    xte = np.asarray(xte, dtype=np.float32)
    ytr = np.asarray(ytr, dtype=np.float32)
    mtr = np.asarray(mtr)
    # 训练集姿态均值 (掩码加权)
    pose = (np.where(mtr[..., None], ytr, 0).sum(0) / mtr.sum(0)[:, None]).astype('float32')
    d2 = (np.square(xte).sum(1)[:, None] + np.square(xtr).sum(1)[None, :]
          - 2.0 * (xte @ xtr.T))
    idx = np.argpartition(d2, kth=min(k, len(xtr) - 1), axis=1)[:, :k]
    out = np.zeros((len(xte), 15, 2), dtype=np.float32)
    for i in range(len(xte)):
        sel = idx[i]
        m = mtr[sel]
        cnt = m.sum(0)
        good = cnt > 0
        out[i, good] = (ytr[sel][:, good].sum(0) / cnt[good, None])
        out[i, ~good] = pose[~good]
    return out


def masked_loss(pred, target, mask, beta=.05):
    losses = F.smooth_l1_loss(pred, target, reduction='none', beta=beta).mean(-1)
    return (losses * mask).sum() / mask.sum().clamp(min=1)


def weighted_masked_loss(pred, target, mask, weight, beta=.05):
    """E2: 带逐样本/逐关节权重的 masked L1 (权重乘到 mask 上再归一化)。"""
    losses = F.smooth_l1_loss(pred, target, reduction='none', beta=beta).mean(-1)
    w = mask.float() * weight
    return (losses * w).sum() / w.sum().clamp(min=1)


def bone_lengths(kps):
    """15 关节 -> 14 条骨骼长度, 输出 [..., 14] (官方 PoseLoss 同款)。"""
    out = []
    for s, e in BONE_CONNECTIONS:
        v = kps[..., e, :] - kps[..., s, :]
        out.append(torch.sqrt((v ** 2).sum(-1) + 1e-8))
    return torch.stack(out, dim=-1)


def masked_bone_loss(pred, target, mask, beta=.05):
    """官方骨骼长度损失 (掩蔽口径): 两端关节都有效的骨骼才计入。"""
    losses = F.smooth_l1_loss(bone_lengths(pred), bone_lengths(target),
                              reduction='none', beta=beta)
    bm = torch.stack([mask[..., s] * mask[..., e] for s, e in BONE_CONNECTIONS],
                     dim=-1)
    return (losses * bm).sum() / bm.sum().clamp(min=1)


# ----------------------------------------------------------------------
# P1 运动学/时序损失 (可微, 默认权重 0 不启用)
# ----------------------------------------------------------------------
def torch_joint_angles(pose, mask):
    """可微关节角 (弧度, 11 个: 8 个四点角 + 3 个朝向角), 定义同 joint_angles。"""
    angs, oks = [], []
    for _, a, b, c in ANGLE_TRIPLES:
        v1 = pose[:, a] - pose[:, b]
        v2 = pose[:, c] - pose[:, b]
        n1 = torch.sqrt((v1 ** 2).sum(-1) + 1e-12)
        n2 = torch.sqrt((v2 ** 2).sum(-1) + 1e-12)
        cos = (v1 * v2).sum(-1) / (n1 * n2)
        angs.append(torch.acos(torch.clamp(cos, -1.0 + 1e-6, 1.0 - 1e-6)))
        oks.append(mask[:, a] & mask[:, b] & mask[:, c])
    for _, a, b, axis in ORIENT_DEFS:
        v = pose[:, b] - pose[:, a]
        if axis == 'horiz':
            angs.append(torch.atan2(v[:, 1], v[:, 0]))
        else:
            angs.append(torch.atan2(v[:, 0], -v[:, 1]))
        oks.append(mask[:, a] & mask[:, b])
    return torch.stack(angs, dim=1), torch.stack(oks, dim=1)


def masked_angle_loss(pred, target, mask, beta=0.05):
    """关节角损失: 预测角 vs 真值角 (弧度, 环形 wrap), 仅双方关节都有效的角度计入。"""
    pa, pok = torch_joint_angles(pred, mask)
    ta, tok = torch_joint_angles(target, mask)
    ok = (pok & tok).float()
    d = torch.remainder(pa - ta + math.pi, 2.0 * math.pi) - math.pi
    loss = F.smooth_l1_loss(d, torch.zeros_like(d), reduction='none', beta=beta)
    return (loss * ok).sum() / ok.sum().clamp(min=1)


# 解剖范围 (度): 肘屈曲×2, 膝屈曲×2, 肩抬举×2, 髋张开×2; 朝向角是周期量不设范围
_ANAT_DEG = [(0.0, 160.0)] * 4 + [(0.0, 180.0)] * 4


def masked_limit_loss(pred, mask, beta=0.05):
    """解剖范围 hinge 惩罚: 预测关节角超出 [lo, hi] 的部分, 仅预测有效角度计入。"""
    pa, pok = torch_joint_angles(pred, mask)
    n = len(_ANAT_DEG)
    lo = torch.tensor([d[0] * math.pi / 180.0 for d in _ANAT_DEG], device=pa.device)
    hi = torch.tensor([d[1] * math.pi / 180.0 for d in _ANAT_DEG], device=pa.device)
    pa8 = pa[:, :n]
    ok = pok[:, :n].float()
    viol = F.relu(lo[None] - pa8) + F.relu(pa8 - hi[None])
    loss = F.smooth_l1_loss(viol, torch.zeros_like(viol), reduction='none', beta=beta)
    return (loss * ok).sum() / ok.sum().clamp(min=1)


SYM_PAIRS = [(2, 5), (3, 6), (4, 7), (9, 12), (10, 13), (11, 14)]  # R<->L: 肩肘腕髋膝踝


def masked_sym_loss(pred, mask, beta=0.05):
    """遮挡感知左右对称先验: 一侧关节无标签而对侧有效时,
    要求预测的遮挡侧落在对侧关于躯干中线 (MidHip-Neck) 的镜像位置。"""
    a = pred[:, 8]; b = pred[:, 1]
    v = b - a
    v = v / torch.sqrt((v ** 2).sum(-1, keepdim=True) + 1e-8)
    tot = pred.new_tensor(0.0); cnt = pred.new_tensor(0.0)
    for r, l in SYM_PAIRS:
        for src_j, tgt_j in ((l, r), (r, l)):
            w = (~mask[:, tgt_j]).float() * mask[:, src_j].float()
            if float(w.sum()) <= 0:
                continue
            d = pred[:, src_j] - a
            proj = (d * v).sum(-1, keepdim=True) * v
            mir = a + 2.0 * proj - d
            err = F.smooth_l1_loss(pred[:, tgt_j], mir, reduction='none',
                                   beta=beta).mean(-1)
            tot = tot + (err * w).sum()
            cnt = cnt + w.sum()
    return tot / cnt.clamp(min=1)


class ChunkBatchSampler:
    """按文件内连续窗口分块采样: 每批由若干连续窗口块组成,
    使相邻窗口落在同一批内, 供时序一致性损失配对 (零额外前向)。"""

    def __init__(self, samples, batch_size=64, chunk=16, seed=42):
        self.batch_size = batch_size
        self.chunk = max(2, chunk)
        self.n_chunks = max(1, batch_size // self.chunk)
        by_rec = collections.OrderedDict()
        for i, (ri, s, e) in enumerate(samples):
            by_rec.setdefault(ri, []).append(i)
        self.chunks = []
        for ri, idxs in by_rec.items():
            n = len(idxs)
            if n < 2:
                continue
            if n <= self.chunk:
                self.chunks.append(idxs)
            else:
                for p in range(0, n - self.chunk + 1):
                    self.chunks.append(idxs[p:p + self.chunk])
        self.n_batches = max(1, int(np.ceil(len(samples) / float(batch_size))))
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            picks = self.rng.randint(0, len(self.chunks), size=self.n_chunks)
            for p in picks:
                batch.extend(self.chunks[p])
            yield batch[:self.batch_size]

    def __len__(self):
        return self.n_batches


def trend_metrics(pred, y, mask, mean_pose, src=None, frame=None, action=None):
    """『姿态变化趋势』分层指标 (L1~L4)。

    Δ = 坐标 - 训练集平均姿态 (常数基线的预测)
      L1 幅度对   |ΔP| / |ΔT|            1.0 = 幅度匹配
      L2 方向对   cos(ΔP, ΔT)            >0 = 方向对 (逐关节)
      L3 时序对   逐(文件,关节)位移时序相关  >0 = 起停节奏对
      L4 可判别   AUROC(动作窗 vs 静止窗)    >0.5 = 分得出动/静

    为什么需要这几层: PCK@20 是逐点精度指标, 模型可以"每个零件都对但
    装配和时机不对"从而 PCK 很低 (实测 AX210: L2=0.98 但 L5=10%)。
    趋势指标能把这两件事分开。
    """
    out = {}
    dP = pred - mean_pose[None]
    dT = y - mean_pose[None]
    ap = np.linalg.norm(dP, axis=-1)
    at = np.linalg.norm(dT, axis=-1)
    m = mask.copy()
    out['amp_ratio'] = float(ap[m].mean() / max(at[m].mean(), 1e-12))

    num = (dP * dT).sum(-1)
    den = np.linalg.norm(dP, axis=-1) * np.linalg.norm(dT, axis=-1)
    cos = np.where(den > 1e-9, num / np.maximum(den, 1e-12), np.nan)
    csel = cos[m]
    csel = csel[np.isfinite(csel)]
    out['dir_cos'] = float(np.median(csel)) if csel.size else float('nan')

    # L3 时序: 同一文件内, 位移幅度的时序相关
    if src is not None and frame is not None:
        rs = []
        for s in sorted(set(src.tolist())):
            idx = np.flatnonzero(src == s)
            if len(idx) < 8:
                continue
            idx = idx[np.argsort(frame[idx])]
            for j in range(15):
                mj = mask[idx, j]
                if mj.sum() < 8:
                    continue
                a = ap[idx, j][mj]
                b = at[idx, j][mj]
                if a.std() < 1e-9 or b.std() < 1e-9:
                    continue
                r = np.corrcoef(a, b)[0, 1]
                if np.isfinite(r):
                    rs.append(r)
        out['temporal_corr'] = float(np.median(rs)) if rs else float('nan')

    # L4 可判别: 动作窗 vs 静止窗
    if action is not None:
        lab = (action != 'stand')
        if lab.sum() > 0 and (~lab).sum() > 0:
            score = ap.sum(1)
            pos = score[lab]
            neg = score[~lab]
            cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
            out['auroc'] = float(cnt / (len(pos) * len(neg)))
            out['amp_ratio_motion'] = float(pos.mean() / max(neg.mean(), 1e-12))
    return out


# ----------------------------------------------------------------------
# 划分 (方案B)
# ----------------------------------------------------------------------
def split_scheme_b(records):
    """train = 受试者1+2, val = 受试者1 的部分文件, test = 受试者3。

    ⚠️ 这个划分的 **val 不可用于选模型** (实测 val E3 与 test E3 相关性只有
    r=0.068)。原因: val 全部来自受试者1 且每个动作只有 1 个文件, 所以
    val 测的是"记住受试者1", test 测的是"泛化到受试者3" —— 两者不是同一件事。
    同一个 val 曲线选不同 epoch, test 能差 17%。

    要做可靠的跨人选模型, 请用 split_cross_subject() (留一受试者交叉验证)。
    保留这个划分是为了和历史实验对齐。
    """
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


def split_file_level(records, seed=42, train_ratio=0.7, val_ratio=0.15):
    """官方 WiFlow 同口径划分: 全部文件随机打乱, 按 70/15/15 切分。

    对应官方 repo dataset.py::create_preprocessed_train_val_test_loaders:
        file_indices = dataset.get_file_indices()
        random.shuffle(file_indices)
        train = 前 70%, val = 15%, test = 余下
    关键: **不按受试者分组** —— 测试集里的受试者都在训练集出现过。
    这正是官方论文报成绩的口径 (同人/混合), 与 cross/loso 的跨人口径不同。
    这里固定随机种子, 保证可复现。
    """
    files = sorted(set(r['file'] for r in records))
    n = len(files)
    n_tr = int(np.floor(train_ratio * n))
    n_va = int(np.floor(val_ratio * n))
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    tr_f = set(files[i] for i in idx[:n_tr])
    va_f = set(files[i] for i in idx[n_tr:n_tr + n_va])
    te_f = set(files[i] for i in idx[n_tr + n_va:])
    train = [r for r in records if r['file'] in tr_f]
    val = [r for r in records if r['file'] in va_f]
    test = [r for r in records if r['file'] in te_f]
    return train, val, test


def split_cross_subject(records, val_subject=2, test_subject=3):
    """留一受试者划分: val 受试者2, test 受试者3, train 受试者1。

    为什么需要这个 (本轮最重要的发现):
        原划分 (split_scheme_b) 的 val 全部来自受试者1, 所以
        **val 最优 E3 与 test E3 的相关性只有 r = 0.068** (n=15) ——
        按 val 选模型基本等于随机, 同一个 val 曲线选不同 epoch,
        test E3 能差 17% (0.2927 vs 0.3427)。

        根因: val 测的是"记住受试者1", test 测的是"泛化到受试者3"。
        **选模型的判据必须和评测目标同分布**, 所以 val 必须是**没见过的受试者**。

        直接证据 (diag_ax210_split_design.py, 同一份权重):
            受试者1 seen    E3 = 0.6070
            受试者2 seen    E3 = 0.7210
            受试者3 unseen  E3 = 0.3427    <- 跨人损失 2 倍
        legacy 的 val 是 seen (0.60), test 是 unseen (0.34), 不在一个量级。

        划分:
            train = 受试者1 (全部 29 个文件)
            val   = 受试者2 (全部 32 个文件)   <- 跨人, 与 test 同性质
            test  = 受试者3 (全部 27 个文件)   <- 跨人

    ⚠️ 已知局限: 受试者1 **没有 bend 动作** (采集时漏了), 所以 train 里
        没有 bend, 跨人划分下 bend 只能靠受试者2/3 提供。这会让 test 的
        bend 分数偏低, 但不影响其他动作的横向比较。
        要彻底解决需要补采受试者1 的 bend。
    """
    train = [r for r in records if r['subject'] not in (val_subject, test_subject)]
    val = [r for r in records if r['subject'] == val_subject]
    test = [r for r in records if r['subject'] == test_subject]
    return train, val, test


def split_cross_subject_losubject(records, fold=0, subjects=(1, 2, 3)):
    """留一受试者交叉验证 (LOSO): 三个受试者轮流当 test / val / train。

    fold=0:  train=受试者3, val=受试者2, test=受试者1
    fold=1:  train=受试者1, val=受试者3, test=受试者2
    fold=2:  train=受试者2, val=受试者1, test=受试者3

    为什么需要这个 (比单次划分更重要):
        只有 3 个受试者, 而**跨人评估的方差主要由"换成哪个人"决定**
        (实测: seen 受试者 E3 = 0.61~0.72, unseen E3 = 0.34)。
        单次划分 (只把受试者3 当 test) 的结论不稳 —— 换一个人当 test,
        排名可能就变了。LOSO 让 3 个人都当过 test, 结论才站得住。

        每次划分的性质:
            val  = 训练时**没见过**的人  -> 与 test 同性质, 能预测 test
            test = 训练时**没见过**的人  -> 纯跨人评测
            train = 第三个人

        ⚠️ 每个 fold 的 train 只有 1 个受试者, 所以**每个 fold 的绝对分数
           会低于"两受试者训练"的 legacy 划分**。要比较架构优劣, 应该
           比较同一 fold 内的分数, 或者用 3 个 fold 的均值。
    """
    subs = list(subjects)
    if not 0 <= fold < len(subs):
        raise ValueError('fold 超出范围')
    test_s = subs[fold]
    val_s = subs[(fold + 1) % len(subs)]
    train_s = subs[(fold + 2) % len(subs)]
    train = [r for r in records if r['subject'] == train_s]
    val = [r for r in records if r['subject'] == val_s]
    test = [r for r in records if r['subject'] == test_s]
    return train, val, test


def split_cross_subject_leave2in(records, fold=0, subjects=(1, 2, 3)):
    """E1: 两人训练、留一受试者测试 (leave-two-in-one-out)。

    fold=0: train=受试者2+3, test=受试者1
    fold=1: train=受试者1+3, test=受试者2
    fold=2: train=受试者1+2, test=受试者3  (与 cross 的 test 相同, 可直接对比)

    ⚠️ 只有 3 个受试者、没有第 4 个未见受试者可做 val:
       val 留空, 不做选模, 用最后一轮权重 (固定 epoch 训练, 另报 test 曲线作诊断)。
       不能拿 seen 的人当 val —— legacy 的教训是 val 与 test 相关只有 r=0.068。
    """
    subs = list(subjects)
    if not 0 <= fold < len(subs):
        raise ValueError('fold 超出范围')
    test_s = subs[fold]
    train_s = [s for s in subs if s != test_s]
    train = [r for r in records if r['subject'] in train_s]
    test = [r for r in records if r['subject'] == test_s]
    return train, [], test


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def predict(model, ds, batch=128, dual=False, with_motion=False):
    model.eval()
    pp, yy, mm, mo = [], [], [], []
    for batch_data in DataLoader(ds, batch_size=batch, shuffle=False):
        if dual:
            xa, xd, y, m, _ = batch_data
            if with_motion:
                p, mp = model(xa, xd, return_motion=True)
                mo.append(mp.cpu().numpy())
            else:
                p = model(xa, xd)
        else:
            x, y, m, _ = batch_data
            p = model(x)
        p = p.cpu().numpy()
        if not np.isfinite(p).all():
            raise ValueError('nonfinite prediction')
        pp.append(p); yy.append(y.numpy()); mm.append(m.numpy())
    out = (np.concatenate(pp), np.concatenate(yy), np.concatenate(mm))
    if with_motion:
        return out + (np.concatenate(mo),)
    return out


@torch.no_grad()
def estimate_backbone_const(model, ds, max_batches=40, batch=128, dual=False):
    """官方 backbone (冻结权重) 在训练集上的常数输出 —— 残差基线的偏移基点。

    官方 backbone 是绝对姿态预测器, 它的输出本身已经是"从 CSI 推出的姿态"。
    要把基线换成我们的 mean_pose, 必须先知道 backbone 自己猜的是哪套姿态,
    再做差值:  out = backbone(x) + (mean_pose - backbone_const)。
    """
    model.eval()
    acc = []
    for i, batch_data in enumerate(DataLoader(ds, batch_size=batch, shuffle=False)):
        if i >= max_batches:
            break
        if dual:
            xa, xd, _, _, _ = batch_data
            out = model.branch_amp.backbone(
                model.branch_amp.adapter(xa)).cpu().numpy()
        else:
            x, _, _, _ = batch_data
            out = model.backbone(model.adapter(x)).cpu().numpy()
        acc.append(out.reshape(-1, 15, 2).mean(0))
    return np.mean(acc, axis=0).astype('float32')


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default=OUT_ROOT)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split-seed', type=int, default=-1,
                    help='file 划分的随机种子 (-1=跟随 --seed); 多 seed 集成时固定为 42 保证同一划分')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--adapter-lr', type=float, default=1e-3)
    ap.add_argument('--backbone-lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--motion-only', action='store_true',
                    help='只保留整段落在动作区间内的窗口 (切段含大量站立静帧)')
    ap.add_argument('--no-residual', action='store_true',
                    help='不用 mean_pose 残差基线 (网络直接输出绝对姿态)')
    ap.add_argument('--feat', default='amp',
                    choices=['amp', 'diff', 'diffabs', 'ampdiff', 'scvar', 'ampscvar'],
                    help='输入特征: amp=log1p幅度(原版) diff=时间差分 '
                         'diffabs=差分绝对值 ampdiff=幅度+差分拼接 '
                         'scvar=子载波间方差(4维) ampscvar=幅度+子载波方差')
    ap.add_argument('--norm', default='none',
                    choices=['none', 'perlink'],
                    help='归一化: none=只有全局 zscore '
                         'perlink=每条链路单独 L2 归一化 (消掉链路增益差 6 倍)')
    ap.add_argument('--knn-k', type=int, default=5,
                    help='kNN 基线的近邻数')
    ap.add_argument('--select', default='pose',
                    choices=['pck', 'exc', 'auroc', 'combo', 'pose', 'mpe'],
                    help='最优 epoch 的选择标准: '
                         'pose=姿态语义(默认, 关节角误差, 毕设定位对应) '
                         'pck=PCK@20(被站立帧主导, 基线就有0.89) '
                         'exc=活跃关节PCK(真值在动的关节上, 有区分力) '
                         'auroc=动静判别AUROC '
                         'combo=E3与E4的加权 (解两者优化冲突) '
                         'mpe=val MPJPE 最小 (官方同款)')
    ap.add_argument('--loss-beta', type=float, default=0.05,
                    help='位置 smooth-L1 的 beta (官方 0.1)')
    ap.add_argument('--bone-weight', type=float, default=0.0,
                    help='骨骼长度损失权重 (官方 0.2, 默认 0 关闭)')
    ap.add_argument('--weight-decay', type=float, default=1e-4,
                    help='AdamW weight decay (官方 5e-5)')
    ap.add_argument('--grad-clip', type=float, default=1.0,
                    help='梯度裁剪 max_norm (官方 1.0, <=0 关闭)')
    ap.add_argument('--scheduler', default='none', choices=['none', 'plateau'],
                    help='学习率调度: none / plateau (官方 ReduceLROnPlateau, '
                         'factor=0.5 patience=3 cooldown=1 监控 val MPJPE)')
    ap.add_argument('--early-stop', type=int, default=0,
                    help='val MPJPE 连续多少轮不改善就早停 (官方 5, 0 关闭)')
    ap.add_argument('--dual', action='store_true',
                    help='双分支: amp 分支 + diff 分支, 门控融合 '
                         '(实测硬拼成 384 维会让 diff 的动态信息被 amp 淹没)')
    ap.add_argument('--split', default='cross',
                    choices=['legacy', 'cross', 'loso', 'l2o', 'file'],
                    help='数据划分: '
                         'legacy=train受试1+2, val=受试1每动作1个文件 (历史口径) '
                         'cross=train受试1, val=受试2, test=受试3 (默认; '
                         'legacy 的 val 与 test 相关性只有 r=0.068, 不可用于选模型) '
                         'loso=留一受试者交叉验证 (配合 --fold 轮换) '
                         'l2o=E1 两人训练留一测试 (train=2人, test=1人, 无 val, '
                         '固定 epoch 用最后一轮权重; 配合 --fold 轮换) '
                         'file=官方同口径: 全部文件随机打乱按 70/15/15 划分, '
                         '不按受试者分组 (训练/测试受试者重叠, 同人混合)')
    ap.add_argument('--fold', type=int, default=0,
                    help='loso 的 fold: 0=train受试3/val受试2/test受试1, '
                         '1=train受试1/val受试3/test受试2, '
                         '2=train受试2/val受试1/test受试3; '
                         'l2o 的 fold: 0=train受试2+3/test受试1, '
                         '1=train受试1+3/test受试2, 2=train受试1+2/test受试3')
    ap.add_argument('--arch', default='adapter',
                    choices=['adapter', 'native'],
                    help='架构: adapter=192->540适配器+官方backbone(全官方权重) '
                         'native=自建192维encoder+官方decoder(只有decoder用官方权重)')
    ap.add_argument('--motion-weight', type=float, default=0.0,
                    help='辅助头(窗口运动量回归)的损失权重')
    ap.add_argument('--dev-weight', type=float, default=0.0,
                    help='E2 样本加权: 窗口权重 w=1+λ*clip(d/τ,0,1) '
                         '(d=末帧真值相对站立参考的平均偏离, τ=0.2*躯干长; 站立帧权重=1)')
    ap.add_argument('--joint-weight', type=float, default=1.0,
                    help='E2 关节加权: 活跃关节(真值偏离>τ)的损失权重倍数 (非活跃=1)')
    ap.add_argument('--delta-weight', type=float, default=0.0,
                    help='E2 显式偏离监督: 新增 delta_head 回归 Δ=姿态-站立参考, 损失权重')
    ap.add_argument('--min-excursion', type=float, default=None,
                    help='训练时只保留相对站立参考偏离 >= 该值的窗口 (剔除静止帧)')
    ap.add_argument('--angle-weight', type=float, default=0.0,
                    help='P1 关节角损失权重 (预测角 vs 真值角, 弧度 smooth-L1, 环形 wrap)')
    ap.add_argument('--angle-beta', type=float, default=0.05,
                    help='关节角 smooth-L1 beta (弧度)')
    ap.add_argument('--limit-weight', type=float, default=0.0,
                    help='P1 解剖范围 hinge 权重 (肘/膝 0~160°, 肩/髋 0~180°)')
    ap.add_argument('--sym-weight', type=float, default=0.0,
                    help='P1 遮挡感知左右对称先验权重 (无标签侧预测=对侧镜像)')
    ap.add_argument('--temporal-weight', type=float, default=0.0,
                    help='P1 时序一致性损失权重: ||(P_t-P_{t-1})-(Y_t-Y_{t-1})||')
    ap.add_argument('--temporal-beta', type=float, default=0.01,
                    help='时序一致性 smooth-L1 beta')
    ap.add_argument('--chunk-size', type=int, default=16,
                    help='时序损失开启时的连续窗口块大小 (每批 batch/chunk 块)')
    ap.add_argument('--chunk-sampler', action='store_true',
                    help='强制使用连续窗口分块采样 (消融: 隔离批组成影响)')
    args = ap.parse_args()
    if args.delta_weight > 0 and not args.dual:
        raise SystemExit('--delta-weight 只支持 --dual 双分支模型')

    seed_all(args.seed)
    out = args.out
    os.makedirs(out, exist_ok=True)

    records = load_records(args.data)
    if args.split == 'cross':
        train_recs, val_recs, test_recs = split_cross_subject(records)
        print("留一受试者划分 (跨人评测, val 与 test 同性质)")
        print("train: 受试者1 (全部) | val: 受试者2 (全部) | test: 受试者3")
    elif args.split == 'loso':
        train_recs, val_recs, test_recs = split_cross_subject_losubject(
            records, fold=args.fold)
        subs = sorted(set(r['subject'] for r in records))
        print("留一受试者交叉验证 fold=%d" % args.fold)
        print("train: 受试者%d | val: 受试者%d | test: 受试者%d"
              % (train_recs[0]['subject'], val_recs[0]['subject'],
                 test_recs[0]['subject']))
    elif args.split == 'l2o':
        train_recs, val_recs, test_recs = split_cross_subject_leave2in(
            records, fold=args.fold)
        tr_subs = sorted(set(r['subject'] for r in train_recs))
        print("E1 两人训练留一受试者 fold=%d (无未见 val, 固定 epoch, 最后一轮权重)"
              % args.fold)
        print("train: 受试者%s (各全部) | val: 无 | test: 受试者%d"
              % ('+'.join(map(str, tr_subs)), test_recs[0]['subject']))
    elif args.split == 'file':
        sseed = args.split_seed if args.split_seed >= 0 else args.seed
        train_recs, val_recs, test_recs = split_file_level(records, seed=sseed)
        print("官方同口径划分: 全部文件随机打乱 70/15/15 (不按受试者分组)")
        print("train 文件 %d | val 文件 %d | test 文件 %d"
              % (len(set(r['file'] for r in train_recs)),
                 len(set(r['file'] for r in val_recs)),
                 len(set(r['file'] for r in test_recs))))
        print("train 受试者: %s | test 受试者: %s"
              % (sorted(set(r['subject'] for r in train_recs)),
                 sorted(set(r['subject'] for r in test_recs))))
    else:
        train_recs, val_recs, test_recs = split_scheme_b(records)
        print("方案B (AX210 192维 -> WiFlow 540维适配器)")
        print("train: 受试者%d + 受试者%d | val: 受试者1 部分 | test: 受试者3"
              % (1, 2))
    if args.split == 'l2o':
        split_desc = ('train=受试者%s, val=无, test=受试者%d (E1 l2o fold=%d)'
                      % ('+'.join(map(str, sorted(set(r['subject'] for r in train_recs)))),
                         test_recs[0]['subject'], args.fold))
    elif args.split == 'loso':
        split_desc = ('train=受试者%d, val=受试者%d, test=受试者%d (LOSO fold=%d)'
                      % (train_recs[0]['subject'], val_recs[0]['subject'],
                         test_recs[0]['subject'], args.fold))
    elif args.split == 'cross':
        split_desc = 'train=受试者1, val=受试者2, test=受试者3 (留一受试者)'
    elif args.split == 'file':
        split_desc = ('官方同口径: 全部文件随机 70/15/15 (不按受试者分组, '
                      'train受试者%s)' % sorted(set(r['subject'] for r in train_recs)))
    else:
        split_desc = 'train=受试者1+2, val=受试者1部分, test=受试者3'
    print("记录数 train %d / val %d / test %d" % (len(train_recs), len(val_recs), len(test_recs)))
    print("train 动作: %s" % sorted(set(r['action'] for r in train_recs)))
    print("test  动作: %s" % sorted(set(r['action'] for r in test_recs)))

    prep = fit_preprocessing(train_recs, feat=args.feat, norm=args.norm)
    in_dim = prep['csi_mean'].shape[0]
    print("特征: %s  输入维度 %d" % (args.feat, in_dim))
    # 站立参考姿态 (给 min_excursion 过滤用)
    ref_for_filter = standing_ref_poses(records)
    ds_tr = SeqDataset(train_recs, prep, motion_only=args.motion_only,
                        dual=args.dual, min_excursion=args.min_excursion,
                        ref_poses=ref_for_filter); ds_tr.attach(prep)
    ds_va = SeqDataset(val_recs, prep, motion_only=args.motion_only,
                        dual=args.dual) if val_recs else None
    if ds_va:
        ds_va.attach(prep)
    ds_te = SeqDataset(test_recs, prep, motion_only=args.motion_only,
                       dual=args.dual); ds_te.attach(prep)
    print("窗口数 train %d / val %d / test %d"
          % (len(ds_tr), len(ds_va) if ds_va else 0, len(ds_te)))
    if args.min_excursion is not None:
        print("  (已剔除偏离 < %.4f 的静止窗口)" % args.min_excursion)
    if not ds_tr.samples:
        raise SystemExit("没有可用窗口 (motion_only 过滤后为空)")

    if args.dual:
        model = DualBranchPoseModel(
            dropout=args.dropout, residual=not args.no_residual,
            mean_pose=prep['mean_pose'], in_dim=in_dim,
            diff_dim=prep['prep_diff']['csi_mean'].shape[0],
            with_motion_head=args.motion_weight > 0, arch=args.arch,
            with_delta_head=args.delta_weight > 0)
        load_report = model.load_official(PRETRAINED)
        print("官方 backbone 加载 (双分支, arch=%s): %d 个张量, missing=%s, unexpected=%s"
              % (args.arch, load_report['tensors'], load_report['missing_keys'],
                 load_report['unexpected_keys']))
    elif args.arch == 'native':
        # 自建 encoder + 官方 decoder
        model = AX210Encoder(in_dim=in_dim, dropout=args.dropout)
        load_report = model.load_official_decoder(PRETRAINED)
        print("官方 decoder 加载 (自建 encoder): %d 个张量, missing=%s"
              % (load_report['loaded'], load_report['missing']))
    else:
        model = AX210WiFlowPoseModel(dropout=args.dropout, residual=not args.no_residual,
                                     mean_pose=prep['mean_pose'], in_dim=in_dim)
        load_report = model.load_official(PRETRAINED)
        print("官方 backbone 加载: %d 个张量, missing=%s, unexpected=%s"
              % (load_report['tensors'], load_report['missing_keys'],
                 load_report['unexpected_keys']))

    # backbone 在冻结官方权重下的常数输出 —— 残差基线的偏移基点
    # (native 架构的 encoder 从零学, 没有"官方常数输出"这个概念, 跳过)
    if not args.no_residual and args.arch != 'native' and not (
            args.dual and args.arch == 'native'):
        backbone_const = estimate_backbone_const(model, ds_tr, dual=args.dual)
        if args.dual:
            model.branch_amp.backbone_const.copy_(
                torch.tensor(backbone_const, dtype=torch.float32))
            model.branch_diff.backbone_const.copy_(
                torch.tensor(backbone_const, dtype=torch.float32))
        else:
            model.backbone_const.copy_(torch.tensor(backbone_const, dtype=torch.float32))
        print("backbone 常数基线 (前 5 关节): %s"
              % np.round(backbone_const[:5], 4).tolist())

    if args.dual:
        if args.arch == 'native':
            # 双分支都用自建 encoder: encoder 从零学(大 lr), decoder 用官方权重(小 lr)
            groups = []
            for br in (model.branch_amp, model.branch_diff):
                groups += [dict(params=br.cnn.parameters(), lr=args.adapter_lr),
                           dict(params=br.up.parameters(), lr=args.adapter_lr),
                           dict(params=br.residual_blocks.parameters(),
                                lr=args.adapter_lr),
                           dict(params=br.attention.parameters(),
                                lr=args.backbone_lr),
                           dict(params=br.decoder.parameters(),
                                lr=args.backbone_lr)]
            groups += [dict(params=model.gate.parameters(), lr=args.adapter_lr)]
            if args.motion_weight > 0:
                groups += [dict(params=model.motion_head.parameters(),
                                lr=args.adapter_lr)]
            if args.delta_weight > 0:
                groups += [dict(params=model.delta_head.parameters(),
                                lr=args.adapter_lr)]
            opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        else:
            groups = [
                dict(params=model.branch_amp.adapter.parameters(), lr=args.adapter_lr),
                dict(params=model.branch_diff.adapter.parameters(), lr=args.adapter_lr),
                dict(params=model.branch_amp.backbone.parameters(), lr=args.backbone_lr),
                dict(params=model.branch_diff.backbone.parameters(), lr=args.backbone_lr),
                dict(params=model.gate.parameters(), lr=args.adapter_lr),
            ]
            if args.motion_weight > 0:
                groups.append(
                    dict(params=model.motion_head.parameters(), lr=args.adapter_lr))
            if args.delta_weight > 0:
                groups.append(
                    dict(params=model.delta_head.parameters(), lr=args.adapter_lr))
            opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    elif args.arch == 'native':
        # encoder 从零学, 需要更大的学习率; decoder 用官方的预训练权重,
        # 用较小的学习率微调
        opt = torch.optim.AdamW([
            dict(params=model.cnn.parameters(), lr=args.adapter_lr),
            dict(params=model.up.parameters(), lr=args.adapter_lr),
            dict(params=model.residual_blocks.parameters(), lr=args.adapter_lr),
            dict(params=model.attention.parameters(), lr=args.backbone_lr),
            dict(params=model.decoder.parameters(), lr=args.backbone_lr),
        ], weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW([
            dict(params=model.adapter.parameters(), lr=args.adapter_lr),
            dict(params=model.backbone.parameters(), lr=args.backbone_lr),
        ], weight_decay=args.weight_decay)
    sched = None
    if args.scheduler == 'plateau':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=0.5, patience=3, cooldown=1, threshold=1e-4,
            min_lr=[g['lr'] / 1000 for g in opt.param_groups])
    # P1 时序一致性: 相邻窗口 (同文件, end-STRIDE) 的全局样本索引映射
    prev_pos = None
    if args.temporal_weight > 0:
        end_map = {(ri, e): i for i, (ri, s, e) in enumerate(ds_tr.samples)}
        prev_pos = np.full(len(ds_tr.samples), -1, dtype=np.int64)
        for i, (ri, s, e) in enumerate(ds_tr.samples):
            j = end_map.get((ri, e - STRIDE))
            if j is not None:
                prev_pos[i] = j
        n_pair = int((prev_pos >= 0).sum())
        print("P1 时序一致性: 可配对相邻窗口 %d/%d (chunk=%d)"
              % (n_pair, len(ds_tr.samples), args.chunk_size))
    if args.angle_weight > 0 or args.limit_weight > 0 or args.sym_weight > 0:
        print("P1 损失权重: angle=%.3f(beta=%.3f) limit=%.3f sym=%.3f"
              % (args.angle_weight, args.angle_beta, args.limit_weight, args.sym_weight))
    if args.temporal_weight > 0 or args.chunk_sampler:
        if args.temporal_weight <= 0:
            print("P1 消融: 仅启用连续窗口分块采样 (chunk=%d)" % args.chunk_size)
        loader = DataLoader(ds_tr, batch_sampler=ChunkBatchSampler(
            ds_tr.samples, batch_size=args.batch, chunk=args.chunk_size,
            seed=args.seed))
    else:
        loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))

    # ---- 基线与门槛 ----
    # 借鉴 csi-pose: 同时报 mean_pose / kNN 两个基线, 取最好者当门槛,
    # 模型必须赢过门槛才算学到了东西。
    ref_poses_all = standing_ref_poses(records)

    # kappa: 从**训练集直立帧**标定 (只用训练集, 避免用测试集信息)
    # 直立帧的判定靠 stand 文件做模板 (站立 AR 实测 4.3, 不能用 csi-pose 的 1.2)
    stand_flags, ar_ref = standing_frame_mask(records)
    ytr_all = np.concatenate([r['kps'] for r in train_recs])
    mtr_all = np.concatenate([r['label_mask'] for r in train_recs])
    str_tr = np.concatenate([[r['subject']] * len(r['kps']) for r in train_recs])
    standing_tr = np.concatenate([stand_flags.get((r['subject'], r['file']),
                                                  np.zeros(len(r['kps']), bool))
                                  for r in train_recs])
    kappa = calibrate_kappa(ytr_all, mtr_all, standing_mask=standing_tr)
    print("站立 AR 参考 (per subject): %s"
          % {k: round(v, 2) for k, v in ar_ref.items()})
    print("躺姿鲁棒分母 kappa = %.3f (从训练集直立帧标定, %d/%d 帧为直立)"
          % (kappa, int(standing_tr.sum()), len(standing_tr)))

    def _labels(ds):
        y = np.array([ds.records[ri]['kps'][en] for ri, _, en in ds.samples])
        m = np.array([ds.masks[ri][en] for ri, _, en in ds.samples])
        s = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
        a = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        return y, m, s, a

    ytr, mtr, str_, atr = _labels(ds_tr)
    xtr = window_features(ds_tr, prep)

    if ds_va:
        yv0, mv0, sv0, av0 = _labels(ds_va)
        base_metric = metric_summary(np.repeat(prep['mean_pose'][None], len(yv0), 0), yv0, mv0)
        print("val mean_pose 基线: PCK@20 %.4f  MPJPE %.4f"
              % (base_metric['pck20'] or 0, base_metric['mpjpe'] or 0))
        # kNN 基线 (特征空间最近邻)
        xva = window_features(ds_va, prep)
        knn_pred = knn_baseline(xtr, ytr, mtr, xva, k=args.knn_k)
        knn_metric = metric_summary(knn_pred, yv0, mv0)
        print("val kNN 基线 (k=%d): PCK@20 %.4f  MPJPE %.4f"
              % (args.knn_k, knn_metric['pck20'] or 0, knn_metric['mpjpe'] or 0))
        base_exc = excursion_metrics(
            np.repeat(prep['mean_pose'][None], len(yv0), 0), yv0, mv0,
            ref_poses_all, sv0, action_labels=av0)
        print("val 活跃关节基线: PCK@20 %.4f  AUROC %.4f"
              % (base_exc.get('pck20_active', float('nan')),
                 base_exc.get('auroc', float('nan'))))
        # 姿态语义基线: 猜训练集平均姿态时的关节角误差
        base_pose = pose_semantics_metrics(
            np.repeat(prep['mean_pose'][None], len(yv0), 0), yv0, mv0,
            prep['mean_pose'], subject=sv0, action_labels=av0,
            src=np.array([ds_va.records[ri]['file'] for ri, _, _ in ds_va.samples]),
            ref_poses=ref_poses_all)
        print("val 姿态语义基线 (猜平均姿态): 关节角误差 %.2f°"
              % (base_pose.get('angle_err') or float('nan')))
    else:
        base_metric = dict(pck20=0.0, mpjpe=1e9)
        knn_metric = dict(pck20=0.0, mpjpe=1e9)
        base_exc = dict(pck20_active=0.0, auroc=0.5)

    best = dict(pck=-1.0, mpjpe=1e9, ep=0, state=None, score=-1.0)
    es_best = float('inf')
    es_wait = 0
    history = []
    l2o_curves = []
    t0 = time.time()
    # 辅助头的目标: 窗口末帧的姿态相对站立参考的平均偏离量 (治 E4 动静判别)
    motion_target = None
    if args.motion_weight > 0:
        motion_target = np.zeros(len(ds_tr.samples), dtype='float32')
        for i, (ri, s, e) in enumerate(ds_tr.samples):
            r = train_recs[ri]
            rf = ref_poses_all.get(r['subject'])
            if rf is None:
                continue
            motion_target[i] = float(np.linalg.norm(
                r['kps'][e] - rf, axis=-1).mean())

    # ---- E2: 动作/关节加权 与 显式偏离监督 的训练目标 ----
    # d_i = 窗口末帧真值相对该受试者站立参考的平均偏离; 活跃关节 = |Δ_j| > τ
    dev_tau = 0.2 * 0.218
    n_tr = len(ds_tr.samples)
    dev_train = np.zeros(n_tr, dtype='float32')
    active_train = np.zeros((n_tr, 15), dtype='float32')
    delta_train = np.zeros((n_tr, 15, 2), dtype='float32')
    for i, (ri, s, e) in enumerate(ds_tr.samples):
        r = train_recs[ri]
        rf = ref_poses_all.get(r['subject'])
        if rf is None:
            continue
        dv = (r['kps'][e] - rf).astype('float32')
        delta_train[i] = dv
        dev_train[i] = float(np.linalg.norm(dv, axis=-1).mean())
        active_train[i] = (np.linalg.norm(dv, axis=-1) > dev_tau).astype('float32')
    if args.dev_weight > 0:
        sample_w = 1.0 + args.dev_weight * np.clip(dev_train / dev_tau, 0, 1)
    else:
        sample_w = np.ones(n_tr, dtype='float32')
    joint_w = 1.0 + (args.joint_weight - 1.0) * active_train
    if args.dev_weight > 0 or args.joint_weight != 1.0 or args.delta_weight > 0:
        print("E2 加权: dev_weight=%.2f joint_weight=%.2f delta_weight=%.2f "
              "(tau=%.4f, 训练窗口 %d, 活跃关节比例 %.1f%%, 样本权重 %.2f~%.2f)"
              % (args.dev_weight, args.joint_weight, args.delta_weight, dev_tau,
                 n_tr, 100 * active_train.mean(), sample_w.min(), sample_w.max()))
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.dual:
            if args.arch == 'native':
                # 双分支自建 encoder: 冻结官方预训练的 decoder 部分
                bbs = []
                for br in (model.branch_amp, model.branch_diff):
                    bbs += [br.attention, br.decoder]
            else:
                bbs = [model.branch_amp.backbone, model.branch_diff.backbone]
        elif args.arch == 'native':
            bbs = [model.attention, model.decoder]   # 官方预训练部分, 先冻结
        else:
            bbs = [model.backbone]
        for bb in bbs:
            for p in bb.parameters():
                p.requires_grad_(ep > args.warmup)
            if ep <= args.warmup:
                bb.eval()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        tot, cnt = 0.0, 0
        for batch_data in loader:
            opt.zero_grad(set_to_none=True)
            delta_pred = None
            if args.dual:
                xa, xd, y, mask, idx = batch_data
                if args.motion_weight > 0 or args.delta_weight > 0:
                    out_m = model(xa, xd, return_motion=True,
                                  return_delta=args.delta_weight > 0)
                    pred = out_m[0]
                    motion_pred = out_m[1] if args.motion_weight > 0 else None
                    delta_pred = out_m[2] if args.delta_weight > 0 else None
                else:
                    pred, motion_pred = model(xa, xd), None
            else:
                x, y, mask, idx = batch_data
                pred = model(x)
                motion_pred = None
            idx_np = idx.numpy()
            if args.dev_weight > 0 or args.joint_weight != 1.0:
                w = torch.from_numpy(sample_w[idx_np]).float()[:, None] * \
                    torch.from_numpy(joint_w[idx_np]).float()
                loss = weighted_masked_loss(pred, y, mask, w, beta=args.loss_beta)
            else:
                loss = masked_loss(pred, y, mask, beta=args.loss_beta)
            if args.bone_weight > 0:
                loss = loss + args.bone_weight * masked_bone_loss(pred, y, mask)
            if args.motion_weight > 0 and motion_pred is not None:
                tgt = motion_target[idx_np]
                loss = loss + args.motion_weight * F.smooth_l1_loss(
                    motion_pred, torch.from_numpy(tgt).float(), beta=.01)
            if args.delta_weight > 0 and delta_pred is not None:
                # 显式偏离监督: Δ = 姿态 - 站立参考, 只在有效关节上算, 活跃关节加权
                td = torch.from_numpy(delta_train[idx_np]).float()
                ld = F.smooth_l1_loss(delta_pred, td, reduction='none',
                                      beta=.05).mean(-1)
                wd = mask.float() * torch.from_numpy(joint_w[idx_np]).float()
                loss = loss + args.delta_weight * (ld * wd).sum() / wd.sum().clamp(min=1)
            if args.angle_weight > 0:
                loss = loss + args.angle_weight * masked_angle_loss(
                    pred, y, mask, beta=args.angle_beta)
            if args.limit_weight > 0:
                loss = loss + args.limit_weight * masked_limit_loss(pred, mask)
            if args.sym_weight > 0:
                loss = loss + args.sym_weight * masked_sym_loss(pred, mask)
            if args.temporal_weight > 0:
                pos_of = {int(v): p for p, v in enumerate(idx_np)}
                pairs = []
                for p, v in enumerate(idx_np):
                    j = int(prev_pos[int(v)])
                    if j >= 0 and j in pos_of:
                        pairs.append((p, pos_of[j]))
                if pairs:
                    ip = torch.tensor([q[0] for q in pairs], dtype=torch.long)
                    iq = torch.tensor([q[1] for q in pairs], dtype=torch.long)
                    mq = mask[ip] & mask[iq]
                    loss = loss + args.temporal_weight * masked_loss(
                        pred[ip] - pred[iq], y[ip] - y[iq], mq, beta=args.temporal_beta)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += float(loss); cnt += 1
        line = dict(epoch=ep, train_loss=tot / max(cnt, 1),
                    lr=opt.param_groups[0]['lr'])
        if ds_va:
            pv, yv, mv = predict(model, ds_va, dual=args.dual)
            mv_metric = metric_summary(pv, yv, mv)
            sv = np.array([ds_va.records[ri]['subject'] for ri, _, _ in ds_va.samples])
            av = np.array([ds_va.records[ri]['action'] for ri, _, _ in ds_va.samples])
            fv = np.array([ds_va.records[ri]['file'] for ri, _, _ in ds_va.samples])
            fvn = np.array([en for _, _, en in ds_va.samples])
            exc = excursion_metrics(pv, yv, mv, ref_poses_all, sv, action_labels=av)
            # 自校准口径: 消掉"人级常数偏置"后再算 E1/E2/E4
            cal_ref = self_calib_ref(pv, sv, av)
            exc_c = excursion_metrics(pv, yv, mv, ref_poses_all, sv,
                                      action_labels=av, calib_ref=cal_ref)
            # 姿态语义口径 (毕设定位对应的指标)
            ps = pose_semantics_metrics(pv, yv, mv, prep['mean_pose'],
                                        subject=sv, action_labels=av,
                                        src=fv, frame=fvn,
                                        ref_poses=ref_poses_all)
            line.update(val_pck20=mv_metric['pck20'], val_mpjpe=mv_metric['mpjpe'],
                        val_pck_active=exc.get('pck20_active'),
                        val_auroc=exc.get('auroc'),
                        val_auroc_calib=exc_c.get('auroc'),
                        val_angle_err=ps.get('angle_err'),
                        val_angle_ratio=ps.get('angle_ratio'))
            # ---- 选模型的标准 (--select) ----
            # pck   : PCK@20, 但被站立帧主导 (基线就有 0.89), 区分力差
            # exc   : 活跃关节 PCK, 只在真值真在动的关节上评估, 有区分力
            # auroc : 动静判别, 衡量"分不分得出动和静"
            # combo : E3 与 E4 的加权 —— 实测两者在优化上冲突
            # pose  : **姿态语义** (默认)。姿态估计的主指标:
            #         活跃关节角误差 (越小越好) + 活跃关节 PCK@20。
            #         两者都是"逐关节几何"口径, 才是姿态估计该用的尺子。
            #         角度对小幅位移极敏感, 坐标 PCK 对小幅位移宽容,
            #         所以两个一起看: score = 0.5*(角误差基线比) + 0.5*(PCK基线比),
            #         两者都赢才算数。
            if args.select == 'pck':
                score = mv_metric['pck20'] if mv_metric['pck20'] is not None else 0.0
                gate = max(base_metric['pck20'] or 0.0, knn_metric['pck20'] or 0.0)
            elif args.select == 'exc':
                score = exc.get('pck20_active') or 0.0
                gate = base_exc.get('pck20_active') or 0.0
            elif args.select == 'auroc':
                score = exc.get('auroc') or 0.0
                gate = base_exc.get('auroc') or 0.0
            elif args.select == 'pose':
                # 角度: 越小越好, 用"相对基线的比"归一 (越小越好 -> 取倒数)
                r = ps.get('angle_ratio')
                ang = (1.0 / r) if (r and r == r and r > 0) else 0.0
                # PCK: 越大越好
                pck_rel = (exc.get('pck20_active') or 0.0) / \
                    max(base_exc.get('pck20_active') or 1.0, 1e-9)
                score = 0.5 * ang + 0.5 * pck_rel
                gate = 1.0     # 角度与 PCK 加权必须超过基线
            elif args.select == 'mpe':
                v = mv_metric['mpjpe']
                score = -(v if v is not None else 1e9)
                gate = -1e9
            else:
                e3 = (exc.get('pck20_active') or 0.0) / \
                    max(base_exc.get('pck20_active') or 1.0, 1e-9)
                e4 = (exc.get('auroc') or 0.0) / max(base_exc.get('auroc') or 1.0, 1e-9)
                score = 0.5 * e3 + 0.5 * e4
                gate = 1.0
            # gate=1.0 表示"E3 和 E4 都必须超过基线"才算数 (两个都赢才更新最优)
            if score > best['score'] and score > gate:
                best = dict(pck=mv_metric['pck20'], mpjpe=mv_metric['mpjpe'], ep=ep,
                            score=score, state={k: v.clone()
                                                for k, v in model.state_dict().items()})
            if sched is not None:
                sched.step(line['val_mpjpe'])
            if args.early_stop > 0:
                v = line['val_mpjpe']
                if v is not None and v < es_best - 1e-9:
                    es_best = v
                    es_wait = 0
                else:
                    es_wait += 1
                    if es_wait >= args.early_stop:
                        print("早停: val MPJPE 连续 %d 轮未改善 (最佳 %.4f @ ep %d)"
                              % (es_wait, es_best, best['ep']), flush=True)
                        history.append(line)
                        break
        history.append(line)
        # E1 l2o: 没有未见 val, 报 test 曲线 (30/40/50/60) 作诊断, 不用于选模
        if args.split == 'l2o' and ep in (30, 40, 50, args.epochs):
            pv2, yv2, mv2 = predict(model, ds_te, dual=args.dual)
            m2 = metric_summary(pv2, yv2, mv2)
            s2 = np.array([ds_te.records[ri]['subject']
                           for ri, _, _ in ds_te.samples])
            a2 = np.array([ds_te.records[ri]['action']
                           for ri, _, _ in ds_te.samples])
            cal2 = self_calib_ref(pv2, s2, a2)
            ec2 = excursion_metrics(pv2, yv2, mv2, ref_poses_all, s2,
                                    action_labels=a2, calib_ref=cal2)
            pa2, pok2 = joint_angles(pv2, mv2)
            ta2, tok2 = joint_angles(yv2, mv2)
            ae2, _ = angle_error(pa2, pok2, ta2, tok2)
            snap = dict(epoch=ep, pck20=m2['pck20'], mpjpe=m2['mpjpe'],
                        angle_err=float(ae2),
                        cal_e1=ec2.get('amp_ratio'), cal_e2=ec2.get('dir_cos'),
                        cal_e4=ec2.get('auroc'),
                        active_pck=ec2.get('pck20_active'))
            l2o_curves.append(snap)
            print("  [l2o test@%d] PCK %.4f MPJPE %.4f 角 %.2f° "
                  "自校E1 %.3f E2 %.3f E4 %.3f 活跃PCK %.3f"
                  % (ep, snap['pck20'], snap['mpjpe'], snap['angle_err'],
                     snap['cal_e1'], snap['cal_e2'], snap['cal_e4'],
                     snap['active_pck']), flush=True)
        if ep % 5 == 0 or ep == 1:
            print("ep %2d loss %.4f lr %.2e %s (%.0fs)" % (
                ep, line['train_loss'], line['lr'],
                ("val pck20 %.4f mpjpe %.4f exc %.4f auroc %.4f 角误差 %.1f°"
                 % (line['val_pck20'], line['val_mpjpe'],
                    line.get('val_pck_active') or 0, line.get('val_auroc') or 0,
                    line.get('val_angle_err') or 0))
                if 'val_pck20' in line else '', time.time() - t0), flush=True)

    if best['state'] is not None:
        model.load_state_dict(best['state'])
        print("最佳 epoch %d (select=%s): score %.4f  val pck20 %.4f mpjpe %.4f"
              % (best['ep'], args.select, best['score'], best['pck'], best['mpjpe']))
    else:
        print("[warn] 没有任何 epoch 赢过基线 (select=%s), 使用最后一轮权重" % args.select)
        if args.split == 'l2o':
            print("l2o: 固定 epoch 训练, 使用最后一轮 (epoch %d) 权重" % args.epochs)
    final_ep = best['ep'] if best['state'] is not None else args.epochs

    torch.save({'state_dict': model.state_dict(), 'preprocessing': prep,
                'actions': sorted(ACTION_CN), 'action_cn': ACTION_CN,
                'window': WINDOW, 'stride': STRIDE, 'ax210_dim': AX210_DIM,
                'best_epoch': final_ep, 'val_pck20': best['pck'],
                'scheme': 'B', 'split': split_desc},
               osp.join(out, 'best_pose_model.pth'))

    # ---- 测试集预测 ----
    pt, yt, mt = predict(model, ds_te, dual=args.dual)
    test_metric = metric_summary(pt, yt, mt)
    # mean_pose 基线 (只猜训练集平均姿态) —— 判断模型是否真的学到了东西
    mp_metric = metric_summary(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt)
    print("\n测试集 mean_pose 基线: PCK@20 %.4f  MPJPE %.4f"
          % (mp_metric['pck20'] or 0, mp_metric['mpjpe'] or 0))
    samples = ds_te.samples
    src = np.array([ds_te.records[ri]['file'] for ri, _, _ in samples])
    frame = np.array([en for _, _, en in samples])
    tsec = np.array([float(ds_te.records[ri]['ts'][en] - ds_te.records[ri]['ts'][0])
                     for ri, _, en in samples])
    action = np.array([ds_te.records[ri]['action'] for ri, _, _ in samples])
    subject = np.array([ds_te.records[ri]['subject'] for ri, _, _ in samples])
    # 真值的**绝对坐标**版本 (画图时用; 指标用 canonical 版本)
    abs_y = np.array([ds_te.records[ri]['original_kps'][en] for ri, _, en in samples],
                     dtype=np.float32)

    np.savez_compressed(osp.join(out, 'preds_test.npz'),
                        pred=pt, Y=yt, mask=mt, src=src, frame=frame, t=tsec,
                        action=action, subject=subject, Y_abs=abs_y)

    # ---- 躺姿鲁棒口径 + kNN 基线 + 门槛判据 ----
    xte = window_features(ds_te, prep)
    knn_pred_te = knn_baseline(xtr, ytr, mtr, xte, k=args.knn_k)
    knn_metric = metric_summary(knn_pred_te, yt, mt)
    print("测试集 kNN 基线 (k=%d): PCK@20 %.4f  MPJPE %.4f"
          % (args.knn_k, knn_metric['pck20'] or 0, knn_metric['mpjpe'] or 0))

    # 站立参考姿态 (E1~E4 的原点)
    ref_poses = standing_ref_poses(records)

    # E4b: 用**辅助头**的输出直接打分做动静判别。
    # 为什么需要: E4 的打分是"姿态偏离幅度之和", 而模型可能"知道动没动"
    # 却没把这个信息体现在骨架输出上 (双分支方案 E4 只有 0.137 但 val 有 0.99)。
    # 辅助头是专门学这个量的, 拿它的输出打分更直接。
    e4b = None
    if args.dual and args.motion_weight > 0:
        _, _, _, motion_pred = predict(model, ds_te, dual=True, with_motion=True)
        lab = (action != 'stand')
        if lab.sum() > 0 and (~lab).sum() > 0:
            pos, neg = motion_pred[lab], motion_pred[~lab]
            cnt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
            e4b = float(cnt / (len(pos) * len(neg)))
            # 与真值偏离量的相关 (辅助头学得准不准)
            rf = np.stack([ref_poses[int(s)] for s in subject])
            true_exc = np.linalg.norm(yt - rf, axis=-1).mean(1)
            r = float(np.corrcoef(motion_pred, true_exc)[0, 1])
            print("E4b (辅助头输出打分): AUROC %.3f   与真值偏离量相关 r=%.3f"
                  % (e4b, r))
            e4b = dict(auroc=e4b, corr_with_true_excursion=r)

    robust = metric_summary_robust(pt, yt, mt, kappa,
                                   ar_ref_by_subj=ar_ref, subject=subject)
    robust_mp = metric_summary_robust(np.repeat(prep['mean_pose'][None], len(yt), 0),
                                      yt, mt, kappa,
                                      ar_ref_by_subj=ar_ref, subject=subject)
    robust_knn = metric_summary_robust(knn_pred_te, yt, mt, kappa,
                                       ar_ref_by_subj=ar_ref, subject=subject)
    print("\n躺姿鲁棒口径 (分母随核心框 AR 自适应, kappa=%.3f):" % kappa)
    print("  %-16s %10s %10s %10s" % ('', '模型', 'mean_pose', 'kNN'))
    print("  %-16s %10.4f %10.4f %10.4f"
          % ('PCK@20', robust['pck20'] or 0, robust_mp['pck20'] or 0,
             robust_knn['pck20'] or 0))
    print("  %-16s %10.4f %10.4f %10.4f"
          % ('PCK@20 躺姿', robust['pck20_lying'] or 0,
             robust_mp['pck20_lying'] or 0, robust_knn['pck20_lying'] or 0))
    print("  %-16s %10.4f %10.4f %10.4f"
          % ('PCK@20 站立', robust['pck20_standing'] or 0,
             robust_mp['pck20_standing'] or 0, robust_knn['pck20_standing'] or 0))
    print("  %-16s %10.4f %10.4f %10.4f"
          % ('MPJPE', robust['mpjpe'] or 0, robust_mp['mpjpe'] or 0,
             robust_knn['mpjpe'] or 0))
    gate = max(robust_mp['pck20'] or 0, robust_knn['pck20'] or 0)
    won = (robust['pck20'] or 0) > gate
    print("  门槛 (mean_pose/kNN 最好者) = %.4f  ->  模型 %s"
          % (gate, '赢过门槛 ✓' if won else '未赢过门槛 ✗'))

    # ---- 逐动作 / 逐受试者指标 ----
    by_action = {}
    for a in sorted(set(action.tolist())):
        idx = np.flatnonzero(action == a)
        m = metric_summary(pt[idx], yt[idx], mt[idx])
        m['robust'] = metric_summary_robust(pt[idx], yt[idx], mt[idx], kappa,
                                           ar_ref_by_subj=ar_ref, subject=subject[idx])
        m['baseline_robust'] = metric_summary_robust(
            np.repeat(prep['mean_pose'][None], len(idx), 0),
            yt[idx], mt[idx], kappa,
            ar_ref_by_subj=ar_ref, subject=subject[idx])
        by_action[a] = m
    with open(osp.join(out, 'per_action.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['action', 'action_cn', 'n_windows',
                                          'pck20', 'mpjpe', 'pck20_robust',
                                          'pck20_lying', 'pck20_standing',
                                          'pck20_baseline_robust'])
        w.writeheader()
        for a, m in by_action.items():
            w.writerow(dict(action=a, action_cn=ACTION_CN.get(a, a),
                            n_windows=m['n_windows'],
                            pck20=m['pck20'], mpjpe=m['mpjpe'],
                            pck20_robust=m['robust']['pck20'],
                            pck20_lying=m['robust']['pck20_lying'],
                            pck20_standing=m['robust']['pck20_standing'],
                            pck20_baseline_robust=m['baseline_robust']['pck20']))

    # ---- 趋势指标 (L1~L4) ----
    trend = trend_metrics(pt, yt, mt, prep['mean_pose'],
                           src=src, frame=frame, action=action)
    trend_base = trend_metrics(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt,
                               prep['mean_pose'], src=src, frame=frame, action=action)

    # ---- 偏离站立参考的跟踪指标 (E1~E4) ----
    # 有区分力的口径: 动作文件里 70~85% 的帧是站立, 所以"猜平均姿态"
    # 就有 PCK@20 = 0.87。用各自受试者的站立姿态作原点, 才问得出
    # "模型有没有跟上姿态变化"。
    exc = excursion_metrics(pt, yt, mt, ref_poses, subject, action_labels=action)
    exc_base = excursion_metrics(np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt,
                                 ref_poses, subject, action_labels=action)
    # 自校准口径: 消掉"人级常数偏置"
    cal_ref = self_calib_ref(pt, subject, action)
    exc_calib = excursion_metrics(pt, yt, mt, ref_poses, subject,
                                  action_labels=action, calib_ref=cal_ref)
    print("\n偏离站立参考的跟踪 (真值在动的关节上评估):")
    print("  %-28s %10s %10s %10s" % ('指标', '模型', '自校准', '常数基线'))
    for key, label in [('amp_ratio', 'E1 幅度比 |dP|/|dT|'),
                       ('dir_cos', 'E2 方向余弦'),
                       ('pck20_active', 'E3 活跃关节 PCK@20'),
                       ('mpjpe_active', 'E3 活跃关节 MPJPE'),
                       ('auroc', 'E4 动静 AUROC'),
                       ('amp_ratio_motion', 'E4 动作/静止 幅度比')]:
        if key in exc or key in exc_base:
            print("  %-28s %10.3f %10.3f %10.3f"
                  % (label, exc.get(key, float('nan')),
                     exc_calib.get(key, float('nan')),
                     exc_base.get(key, float('nan'))))
    if 'n_active_joints' in exc:
        print("  (活跃关节数 %d / %d)" % (exc['n_active_joints'], int(mt.sum())))
    print("  注: '自校准' 列用模型自己的静止输出当原点, 消掉人级常数偏置 "
          "(E4 从 %.3f 变 %.3f)" % (exc.get('auroc', float('nan')),
                                    exc_calib.get('auroc', float('nan'))))

    # ---- 姿态语义指标 (毕设定位对应的主指标) ----
    ps = pose_semantics_metrics(pt, yt, mt, prep['mean_pose'],
                                 subject=subject, action_labels=action,
                                 src=src, frame=frame, ref_poses=ref_poses)
    ps_base = pose_semantics_metrics(
        np.repeat(prep['mean_pose'][None], len(yt), 0), yt, mt,
        prep['mean_pose'], subject=subject, action_labels=action,
        src=src, frame=frame, ref_poses=ref_poses)
    print("\n姿态语义 (毕设定位: 复原「这个人大概是什么姿态」):")
    print("  %-30s %10s %10s" % ('指标', '模型', '猜平均姿态'))
    print("  %-30s %10.2f %10.2f"
          % ('活跃关节角误差 (度)', ps.get('angle_err', float('nan')),
             ps_base.get('angle_err', float('nan'))))
    r = ps.get('angle_ratio')
    print("  %-30s %10.3f %10.3f"
          % ('角误差 / 基线 (<1 胜)', r if r else float('nan'), 1.0))
    print("  %-30s %10.2f %10.2f"
          % ('全部关节角误差 (度, 含静止)', ps.get('angle_err_all', float('nan')),
             ps_base.get('angle_err_all', float('nan'))))
    print("  %-30s %10.3f %10.3f"
          % ('动态比 (帧间变化/真值)', ps.get('dyn_ratio', float('nan')),
             ps_base.get('dyn_ratio', float('nan'))))
    print("  %-30s %10.4f %10.4f"
          % ('跨动作散布', ps.get('act_spread', float('nan')),
             ps_base.get('act_spread', float('nan'))))
    print("  %-30s %10.4f %10.4f"
          % ('同动作内散布', ps.get('within_spread', float('nan')),
             ps_base.get('within_spread', float('nan'))))
    sr = ps.get('spread_ratio')
    print("  %-30s %10.3f %10.3f"
          % ('散布比 (需与真值对照)', sr if sr else float('nan'), 1.0))

    # ---- 跨人可比的指标 (基线离散度小) ----
    # 实测 (diag_ax210_metric_portability.py): 各受试者「猜平均姿态」的基线
    #   PCK_all   0.8893/0.8395/0.8750  -> 离散度 1.06x  可比
    #   MPJPE_all 0.0248/0.0291/0.0254  -> 离散度 1.17x  可比
    #   PCK_active(E3) 0.4042/0.0646/0.1184 -> 离散度 6.25x  不可比!
    # 所以跨人报告必须以 PCK@20 / MPJPE 为主, E3 只作辅助。
    mp_pred = np.repeat(prep['mean_pose'][None], len(yt), 0)
    torso = np.linalg.norm(yt[:, 2] - yt[:, 12], axis=-1)
    print("\n跨人可比的指标 (基线跨人离散度小):")
    print("  %-24s %10s %10s %10s"
          % ('指标', '模型', '常数基线', '改善'))
    for key, label in (('pck20', 'PCK@20 (全部)'),
                       ('mpjpe', 'MPJPE (全部)'),
                       ('mpjpe_norm', 'MPJPE / 躯干长')):
        v = {'pck20': test_metric.get('pck20'),
             'mpjpe': test_metric.get('mpjpe'),
             'mpjpe_norm': (test_metric.get('mpjpe') / float(np.median(
                 torso[torso > .05]))) if test_metric.get('mpjpe') else None}[key]
        b = {'pck20': mp_metric.get('pck20'),
             'mpjpe': mp_metric.get('mpjpe'),
             'mpjpe_norm': (mp_metric.get('mpjpe') / float(np.median(
                 torso[torso > .05]))) if mp_metric.get('mpjpe') else None}[key]
        if v is None or b is None:
            continue
        if key == 'pck20':
            imp = (v - b) / max(b, 1e-9) * 100
            print("  %-24s %10.4f %10.4f %9.1f%%"
                  % (label, v, b, imp))
        else:
            imp = (b - v) / max(b, 1e-9) * 100
            print("  %-24s %10.4f %10.4f %9.1f%%"
                  % (label, v, b, imp))

    # ---- 输出结构: 动作可分性 + 方差四层分解 ----
    # 动作可分性的基线是 0.000 (猜平均姿态) —— 任何显著高于 0 的值都说明
    # 模型不是只会猜平均姿态。上限是真值本身的可分性。
    sep_m, maj = action_separability(pt, action, src, subject)
    sep_t, _ = action_separability(yt, action, src, subject)
    sep_b, _ = action_separability(
        np.repeat(prep['mean_pose'][None], len(yt), 0), action, src, subject)
    vd_m = variance_decomposition(pt, action, subject, src)
    vd_t = variance_decomposition(yt, action, subject, src)
    print("\n输出结构 (判断模型学到的是「动作级信息」还是「只会猜平均姿态」):")
    print("  %-30s %10s %10s %10s"
          % ('动作可分性', '模型', '真值上限', '猜平均姿态'))
    print("  %-30s %10.3f %10.3f %10.3f"
          % ('动作可分性 (岭回归+留一文件)', sep_m, sep_t, sep_b))
    print("  %-30s %10s %10s %10s"
          % ('方差分解', '模型', '真值', ''))
    for key, label in (('var_person', '人级'),
                       ('var_action', '动作|人'),
                       ('var_file', '文件|动作人'),
                       ('var_frame', '帧|文件')):
        print("  %-30s %9.1f%% %9.1f%%"
              % (label, vd_m.get(key, float('nan')) * 100,
                 vd_t.get(key, float('nan')) * 100))

    metrics = dict(scheme='B',
                   split=split_desc,
                   dataset='AX210 192维 (2网卡x96), 20fps',
                   adapter='192->540 Conv1d(线性插值初始化) + 官方 backbone 严格加载',
                   target='body_canonical (MidHip->(0.3,0.3), 躯干->0.218)',
                   feat=args.feat,
                   norm=args.norm,
                   dual=args.dual,
                   motion_weight=args.motion_weight,
                   dev_weight=args.dev_weight,
                   joint_weight=args.joint_weight,
                   delta_weight=args.delta_weight,
                   motion_only=args.motion_only,
                   window=WINDOW, stride=STRIDE, seed=args.seed,
                   best_epoch=final_ep, val_pck20=best['pck'],
                   test_epoch_curve=(l2o_curves if l2o_curves else None),
                   select=args.select,
                   kappa=kappa,
                   test_overall=test_metric, test_by_action=by_action,
                   test_mean_pose_baseline=mp_metric,
                   test_knn_baseline=knn_metric,
                   test_robust=robust,
                   baseline_robust_mean_pose=robust_mp,
                   baseline_robust_knn=robust_knn,
                   gate_baseline_pck20=gate,
                   model_beats_gate=bool(won),
                   test_trend=trend,
                   baseline_trend=trend_base,
                   test_excursion=exc,
                   baseline_excursion=exc_base,
                   test_excursion_calib=exc_calib,
                   test_pose_semantics=ps,
                   baseline_pose_semantics=ps_base,
                   test_portable_metrics=dict(
                       pck20=test_metric.get('pck20'),
                       mpjpe=test_metric.get('mpjpe'),
                       pck20_baseline=mp_metric.get('pck20'),
                       mpjpe_baseline=mp_metric.get('mpjpe')),
                   test_action_separability=sep_m,
                   true_action_separability=sep_t,
                   baseline_action_separability=sep_b,
                   test_variance_decomposition=vd_m,
                   true_variance_decomposition=vd_t,
                   test_e4b_motion_head=e4b,
                   train_actions=sorted(set(r['action'] for r in train_recs)),
                   test_actions=sorted(set(action.tolist())),
                   test_actions_missing=sorted(set(ACTION_CN) - set(action.tolist())),
                   note='test 缺 左抬手/蹲下站起 (采集失败), 这两类无法评估')
    with open(osp.join(out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(osp.join(out, 'history.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)

    print("\n测试集 (受试者3, %d 窗口): PCK@20 %.4f  MPJPE %.4f"
          % (test_metric['n_windows'], test_metric['pck20'] or 0, test_metric['mpjpe'] or 0))

    # ---- 趋势指标 (L1~L4) ----
    print("\n姿态变化趋势 (Δ = 坐标 - 平均姿态):")
    print("  %-24s %10s %10s" % ('指标', '模型', '常数基线'))
    print("  %-24s %10.3f %10.3f" % ('L1 幅度比 |ΔP|/|ΔT|',
                                     trend.get('amp_ratio', float('nan')),
                                     trend_base.get('amp_ratio', float('nan'))))
    print("  %-24s %10.3f %10.3f" % ('L2 方向余弦 (逐关节)',
                                     trend.get('dir_cos', float('nan')),
                                     trend_base.get('dir_cos', float('nan'))))
    print("  %-24s %10.3f %10.3f" % ('L3 时序相关 (逐文件关节)',
                                     trend.get('temporal_corr', float('nan')),
                                     trend_base.get('temporal_corr', float('nan'))))
    print("  %-24s %10.3f %10.3f" % ('L4 AUROC (动作 vs 静止)',
                                     trend.get('auroc', float('nan')),
                                     trend_base.get('auroc', float('nan'))))
    print("  %-24s %10.3f %10.3f" % ('   动作/静止 幅度比',
                                     trend.get('amp_ratio_motion', float('nan')),
                                     trend_base.get('amp_ratio_motion', float('nan'))))
    print("  (L1=1 幅度匹配; L2>0 方向对; L3>0 节奏对; L4>0.5 分得出动静)")

    print("\n逐动作:")
    for a, m in by_action.items():
        print("  %-10s 窗口 %3d  PCK@20 %.4f  MPJPE %.4f"
              % (ACTION_CN.get(a, a), m['n_windows'], m['pck20'] or 0, m['mpjpe'] or 0))
    print("\n输出 -> %s" % out)
    return out


if __name__ == '__main__':
    main()
