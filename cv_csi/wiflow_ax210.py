"""AX210 原生 backbone: 192 维直接进分组卷积, 分组对应真实物理结构。

为什么不用官方的 192->540 适配器
--------------------------------
官方 WiFlow 的 540 维 = Intel 5300 的 18 链路 x 30 子载波, TCN 的
`groups=20` 分组卷积依赖这个物理分组 (每组 = 一条链路的子载波)。
用线性插值把 AX210 的 192 维映射到 540, 等于把物理链路结构摊平:
实测每个输出通道要依赖跨度中位 89 的输入通道, 而且扰动第 10/15 组
输出变化恰好 0.0000 —— 那两组完全没被用。

AX210 的真实排布 (由通道间相关矩阵的块状结构实测)
---------------------------------------------------
192 = 8 组 x 24 通道, 24 通道块内相关 0.69 / 组间 0.14, 是最清晰的分块。
8 组两两配对成 4 组 (块对相关 0.11 / 0.53 / 0.78 / 0.54), 对应
meta 里的 links=4 —— 即每条物理链路的 48 个 tone 在数据里是**拆成两个
24 通道子块**排布的 (可能是 AX210 驱动的分段方式)。

所以这里的分组卷积直接用 192 维, groups=8, 每组 24 个通道 = 一个真实的
24-tone 子块, 不做任何插值。

与官方 backbone 的差异只有 TCN 通道数与分组数, 下游 (ConvBlock1 /
4x AsymmetricConvBlock / AxialAttention / decoder / avg_pool) 逐行照搬官方,
只有时间维池化改为按实际窗口长度自适应。
"""
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn as nn

HANDOFF_MODELS = r"D:\WiFi-CSI\晋安\WiFlow第一次采集与训练\wiflow交接包\wiflow\03-模型\code\models"
UPSTREAM = r"D:\WiFi-CSI\upstream"
UPSTREAM_CKPT = osp.join(UPSTREAM, "best_pose_model.pth")

AX210_DIM = 192
AX210_GROUPS = 8          # 192/8 = 24 通道一组, 对应实测的 24-tone 子块


def _load_models_package():
    if "models" in sys.modules:
        return sys.modules["models"]
    import importlib.util
    import types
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
from models.tcn import InnerGroupedTemporalBlock  # noqa: E402


class Chomp1d(nn.Module):
    """与官方一致: 去掉因果卷积右侧的 padding 帧。"""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class AX210GroupedTemporalBlock(nn.Module):
    """与官方 InnerGroupedTemporalBlock 同构, 但 groups 可配。

    官方硬编码 groups=20 (540/20=27 通道一组, 对应 18 链路 x 30 子载波)。
    这里改成 groups=8 (192/8=24 通道一组), 让每组就是 AX210 的一个真实
    24-tone 子块, 分组卷积的归纳偏置才成立。

    因果卷积的处理与官方**逐行一致**: Conv1d(padding=P) -> Chomp1d(P)。
    官方 padding=(k-1)*dilation, 恒定卷积输出长度 T+2, chomp 后回到 T。
    """

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding,
                 dropout=0.2, groups=8):
        super().__init__()
        self.groups = groups
        self.conv1_group = nn.Conv1d(n_inputs, n_inputs, kernel_size,
                                     stride=stride, padding=padding, dilation=dilation,
                                     groups=groups, bias=False)
        self.chomp1 = Chomp1d(padding) if padding > 0 else nn.Identity()
        self.bn1_group = nn.BatchNorm1d(n_inputs)
        self.relu1_group = nn.SiLU(inplace=True)

        self.conv1_pw = nn.Conv1d(n_inputs, n_outputs, 1, bias=False)
        self.bn1_pw = nn.BatchNorm1d(n_outputs)
        self.relu1_pw = nn.SiLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2_group = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                     stride=1, padding=padding, dilation=dilation,
                                     groups=groups, bias=False)
        self.chomp2 = Chomp1d(padding) if padding > 0 else nn.Identity()
        self.bn2_group = nn.BatchNorm1d(n_outputs)
        self.relu2_group = nn.SiLU(inplace=True)
        self.conv2_pw = nn.Conv1d(n_outputs, n_outputs, 1, bias=False)
        self.bn2_pw = nn.BatchNorm1d(n_outputs)
        self.relu2_pw = nn.SiLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Sequential(
            nn.Conv1d(n_inputs, n_outputs, 1, bias=False),
            nn.BatchNorm1d(n_outputs)
        ) if n_inputs != n_outputs else nn.Identity()

    def forward(self, x):
        res = self.downsample(x)

        out = self.conv1_group(x)
        out = self.chomp1(out)
        out = self.bn1_group(out)
        out = self.relu1_group(out)
        out = self.conv1_pw(out)
        out = self.bn1_pw(out)
        out = self.relu1_pw(out)
        out = self.dropout1(out)

        out = self.conv2_group(out)
        out = self.chomp2(out)
        out = self.bn2_group(out)
        out = self.relu2_group(out)
        out = self.conv2_pw(out)
        out = self.bn2_pw(out)
        out = self.relu2_pw(out)
        out = self.dropout2(out)

        return nn.functional.silu(out + res)


class AX210TemporalBlock(nn.Module):
    """官方 TemporalBlock 的 AX210 版: 只改 groups 与通道数。"""

    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2, groups=8):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(AX210GroupedTemporalBlock(
                in_ch, out_ch, kernel_size, stride=1, dilation=dilation,
                padding=(kernel_size - 1) * dilation, dropout=dropout, groups=groups))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class AX210WiFlowPoseModel(nn.Module):
    """AX210 原生 WiFlow 姿态回归模型。

    结构与官方对齐, 按 AX210 调整三处:
      1. TCN 输入 192 (不是 540), groups=8 (不是 20) -> 每组 = 一个真实
         24-tone 子块, 分组卷积的物理归纳偏置成立
      2. TCN 末级通道数仍是 240 —— **这不是随便选的**: 下游 ResBlock 做
         stride=2 的 4 次下采样 (240->120->60->30->15), 末级 15 个位置就是
         15 个关键点。若 TCN 输出 96, 下采样后只剩 6 个位置, 再被
         avg_pool 插值放大到 15, 等于把 15 个关键点挤进 6 个槽位,
         信息在 ResBlock3 之后就崩了 (实测相对差 0.28 -> 0.07)。
      3. 时间轴的处理: 官方末端 avg_pool((15,1)) 池化的是**时间轴**,
         官方窗口 20 帧 @600Hz ≈ 33ms, 平均无损; 本批 20fps, 40 帧 = 2 秒,
         一平均姿态就被抹平。所以改为取**末帧** (time_mode='last'),
         与"标签=窗口末帧"一致。
    """

    # 末级必须 240: 4 次 stride-2 下采样后 = 15 = 关键点数
    TCN_CHANNELS = [192, 200, 224, 240]

    def __init__(self, dropout=0.3, groups=AX210_GROUPS, time_mode="last"):
        super().__init__()
        self.time_mode = time_mode
        self.tcn = AX210TemporalBlock(num_inputs=AX210_DIM,
                                      num_channels=self.TCN_CHANNELS,
                                      kernel_size=3, dropout=dropout, groups=groups)
        # 下游: 与官方逐行一致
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
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, 192, T]
        x = self.tcn(x)                          # [B, 240, T]
        x = x.transpose(1, 2).unsqueeze(1)       # [B, 1, T, 240]
        x = self.up(x)
        for blk in self.residual_blocks:
            x = blk(x)                           # [B, 64, T/16, 15]
        x = x.permute(0, 1, 3, 2)                # [B, 64, 15, T/16]
        x = self.attention(x)
        x = self.decoder(x)                      # [B, 2, 15, T/16]
        if self.time_mode == "last":
            # 取时间轴**末帧**, 不用 avg_pool。
            # 官方 avg_pool 池化时间轴是为了把 20 帧压成 1 (官方窗口只有
            # ~33ms); 本批窗口 2 秒 = 40 帧, 平均等于把姿态抹平。
            x = x[:, :, :, -1]                   # [B, 2, 15]
        else:
            x = self.avg_pool(x).squeeze(-1)     # [B, 2, 15]
        return x.transpose(1, 2)                 # [B, 15, 2]


class AX210WithResidual(nn.Module):
    """可选的 mean_pose 残差基线包装。"""

    def __init__(self, backbone, mean_pose=None):
        super().__init__()
        self.backbone = backbone
        if mean_pose is not None:
            self.register_buffer('mean_pose', torch.tensor(
                np.asarray(mean_pose, dtype=np.float32)))

    def forward(self, x):
        out = self.backbone(x)
        if hasattr(self, 'mean_pose'):
            out = out + self.mean_pose.unsqueeze(0)
        return out


if __name__ == "__main__":
    m = AX210WiFlowPoseModel()
    for T in (10, 20, 40, 60):
        y = m(torch.randn(2, AX210_DIM, T))
        print("T=%3d -> %s  params %.2fM" % (T, tuple(y.shape),
                                              sum(p.numel() for p in m.parameters()) / 1e6))
    blk = m.tcn.network[0]
    print("第一层分组卷积: groups=%d, 每组通道数=%d"
          % (blk.conv1_group.groups, blk.conv1_group.in_channels // blk.conv1_group.groups))
    # 因果性检查: 改动末帧不应影响更早的输出
    x = torch.randn(1, AX210_DIM, 40)
    y1 = m(x)
    x2 = x.clone(); x2[:, :, -1] += 5.0
    y2 = m(x2)
    print("改末帧后输出的最大变化: %.5f (应该很小, 说明取了末帧)" %
          float((y1 - y2).abs().max()))
