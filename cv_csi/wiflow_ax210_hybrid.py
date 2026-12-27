"""AX210 混合版: 原生 TCN (从零) + 官方下游权重 (严格加载)。

为什么是这个组合
----------------
上一轮的两个极端都不行:
  * 官方权重 + 192->540 线性插值适配器: TCN 的 groups=20 与 540 维的
    Intel5300 链路先验绑定, 适配器把物理结构摊平 (实测第10/15组响应恰好0)
  * 全部从零训练: 下游的"姿态解码"能力 (ConvBlock/ResBlock/Attention/Decoder)
    也要用 411 个窗口学, 直接塌缩到常数 (预测离散度比真值小 1000 倍)

混合版让两个部分各取所长:
  * TCN: 换成 AX210 原生结构 —— 192 输入, groups=8 (每组 24 通道 = 实测的
    真实 24-tone 子块), 末级通道数保持 240
  * 下游: ConvBlock1 / 4x AsymmetricConvBlock / AxialAttention / Decoder
    **与官方逐行一致且末级通道数相同**, 所以官方 upstream 的这批权重
    可以**严格加载**, 直接继承"CSI特征 -> 15个关键点"的解码能力
  * 时间轴: 取末帧 (不是官方的 avg_pool)。因果 TCN 的末帧已经看过整窗,
    而 avg_pool 会把 2 秒窗口平均掉 (官方窗口只有 ~33ms 所以无害)
"""
import importlib.util
import os.path as osp
import sys
import types

import numpy as np
import torch
import torch.nn as nn

from wiflow_ax210 import AX210TemporalBlock, AX210_DIM

HANDOFF_MODELS = r"D:\WiFi-CSI\晋安\WiFlow第一次采集与训练\wiflow交接包\wiflow\03-模型\code\models"
UPSTREAM = r"D:\WiFi-CSI\upstream"
UPSTREAM_CKPT = osp.join(UPSTREAM, "best_pose_model.pth")


def _load_models_package():
    if "models" in sys.modules:
        return sys.modules["models"]
    pkg = types.ModuleType("models")
    pkg.__path__ = [HANDOFF_MODELS]
    sys.modules["models"] = pkg
    for name in ("tcn", "convnet", "attention", "pose_model"):
        path = osp.join(HANDOFF_MODELS, name + ".py")
        spec = importlib.util.spec_from_file_location("models." + name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["models." + name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["models"]


_load_models_package()
from models.convnet import ConvBlock1, AsymmetricConvBlock  # noqa: E402
from models.attention import DualAxialAttention  # noqa: E402


def official_key(k):
    """官方 upstream 键名 -> 当前模型键名 (官方用 att./final_conv. 前缀)。"""
    return k.replace("att.", "attention.").replace("final_conv.", "decoder.")


class AX210HybridPoseModel(nn.Module):
    """AX210 原生 TCN + 官方下游 (权重可严格复用)。"""

    TCN_CHANNELS = [192, 200, 224, 240]     # 末级 240 -> 下游 4 次 stride-2 -> 15

    def __init__(self, dropout=0.3, groups=8, time_mode="last", num_inputs=AX210_DIM):
        super().__init__()
        self.time_mode = time_mode
        self.num_inputs = num_inputs
        # 分组数必须整除输入通道。mag=192 -> 8 组 x 24 通道 (AX210 实测排布);
        # mag+phase=384 -> 16 组 x 24 通道 (每组仍是 24 通道, 物理分组不变)
        assert num_inputs % groups == 0, \
            "输入通道 %d 必须能被 groups=%d 整除" % (num_inputs, groups)
        self.tcn = AX210TemporalBlock(num_inputs=num_inputs,
                                      num_channels=self.TCN_CHANNELS,
                                      kernel_size=3, dropout=dropout, groups=groups)
        # ---- 下游: 与官方逐行一致 ----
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

    # ---- 官方权重复用 ----
    def load_downstream_from_official(self, ckpt=UPSTREAM_CKPT):
        """只加载下游 (up/residual_blocks/attention/decoder), TCN 从零训练。

        官方 TCN 是 540 输入 groups=20, 与 AX210 结构不兼容, 不能复用;
        下游逐行一致且末级通道数相同, 可以严格加载。
        """
        sd = torch.load(ckpt, map_location='cpu', weights_only=True)
        mapped = {official_key(k): v for k, v in sd.items()}
        own = dict(self.state_dict())
        loaded, skipped = [], []
        for k in list(own.keys()):
            if k.startswith('tcn.'):
                continue
            mk = mapped.get(k)
            if mk is not None and mk.shape == own[k].shape:
                own[k] = mk
                loaded.append(k)
            else:
                skipped.append(k)
        self.load_state_dict(own, strict=True)
        return dict(loaded=len(loaded), skipped_downstream=skipped,
                    tcn_from_scratch=sum(1 for k in own if k.startswith('tcn.')),
                    total=len(own))

    def forward(self, x):
        x = self.tcn(x)                          # [B, 240, T]
        x = x.transpose(1, 2).unsqueeze(1)       # [B, 1, T, 240]
        x = self.up(x)
        for blk in self.residual_blocks:
            x = blk(x)                           # [B, 64, T/16, 15]
        x = x.permute(0, 1, 3, 2)                # [B, 64, 15, T/16]
        x = self.attention(x)
        x = self.decoder(x)                      # [B, 2, 15, T/16]
        if self.time_mode == "last":
            x = x[:, :, :, -1]                   # [B, 2, 15]
        else:
            x = self.avg_pool(x).squeeze(-1)     # [B, 2, 15]
        return x.transpose(1, 2)                 # [B, 15, 2]


if __name__ == "__main__":
    for dim in (AX210_DIM, 2 * AX210_DIM):
        m = AX210HybridPoseModel(num_inputs=dim)
        rep = m.load_downstream_from_official()
        print("输入 %d 维: 官方下游权重加载 %d 个张量, TCN 从零 %d 个, 总 %d"
              % (dim, rep['loaded'], rep['tcn_from_scratch'], rep['total']))
        if rep['skipped_downstream']:
            print("  未加载的下游键:", rep['skipped_downstream'])
        for T in (40, 138):
            y = m(torch.randn(2, dim, T))
            print("  T=%3d -> %s  params %.2fM" % (
                T, tuple(y.shape), sum(p.numel() for p in m.parameters()) / 1e6))
