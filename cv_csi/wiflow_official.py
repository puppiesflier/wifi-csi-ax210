"""加载真正的官方 upstream WiFlow 权重 (Intel 5300 网卡数据训练的那份)。

为什么需要单独写: upstream 的 models/__init__.py 导入了一个已不存在的
TemporalConvNet, 且官方 checkpoint 的键名是 att./final_conv. 前缀, 而
当前 handoff 版的 models/ 用 attention./decoder. 前缀 —— 直接 load 会报
missing/unexpected。所以这里做显式键名映射 + 严格加载, 不允许静默部分加载。

官方 upstream 的 models/pose_model.py 与 handoff 版逐行一致 (TCN 通道
[540,440,340,240]), 所以只复用 handoff 的 models/ 组件, 权重用官方的。
"""
import importlib.util
import os
import os.path as osp
import sys
import types

import torch
import torch.nn as nn

HANDOFF_MODELS = r"D:\WiFi-CSI\晋安\WiFlow第一次采集与训练\wiflow交接包\wiflow\03-模型\code\models"
UPSTREAM = r"D:\WiFi-CSI\upstream"
UPSTREAM_CKPT = osp.join(UPSTREAM, "best_pose_model.pth")


def _load_models_package():
    """按文件加载 models 子包, 绕过 upstream 陈旧的 __init__.py。"""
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
from models.pose_model import WiFlowPoseModel  # noqa: E402


def official_key(k):
    """官方键名 -> 当前模型键名。"""
    return k.replace("att.", "attention.").replace("final_conv.", "decoder.")


def load_official_weights(model, ckpt=UPSTREAM_CKPT):
    """严格加载官方权重: 映射后必须一一对应, 缺失/多余都报错。"""
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    mapped = {}
    for k, v in sd.items():
        nk = official_key(k)
        if nk in mapped:
            raise ValueError("键名映射冲突: " + nk)
        mapped[nk] = v
    result = model.load_state_dict(mapped, strict=True)
    return dict(source=ckpt, tensors=len(mapped),
                missing_keys=list(result.missing_keys),
                unexpected_keys=list(result.unexpected_keys))


class AX210WiFlowOfficial(nn.Module):
    """AX210 192维 -> 540维 适配器 + 官方 WiFlow backbone (严格加载)。

    官方 backbone 输入 540 (Intel 5300: 18链路 x 30子载波), 本批是 AX210
    192 维 (2网卡 x 4链路 x 48tone / 96每网卡), 所以用 1x1 卷积适配,
    初始化为线性插值 (与官方 240->540 adapter 同一做法)。
    """

    def __init__(self, ax210_dim=192, dropout=0.3, residual=False, mean_pose=None):
        super().__init__()
        self.ax210_dim = ax210_dim
        self.adapter = nn.Conv1d(ax210_dim, 540, 1)
        self.backbone = WiFlowPoseModel(dropout=dropout)
        self.residual = residual
        if residual:
            base = (np.zeros((15, 2), np.float32) if mean_pose is None
                    else np.asarray(mean_pose, np.float32))
            self.register_buffer("mean_pose", torch.tensor(base))
        with torch.no_grad():
            self.adapter.weight.zero_(); self.adapter.bias.zero_()
            for dst, pos in enumerate(torch.linspace(0, ax210_dim - 1, 540)):
                lo = int(pos); hi = min(lo + 1, ax210_dim - 1); f = float(pos - lo)
                self.adapter.weight[dst, lo, 0] += 1 - f
                self.adapter.weight[dst, hi, 0] += f

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.ax210_dim:
            raise ValueError("expected [B,%d,W], got %s" % (self.ax210_dim, tuple(x.shape)))
        out = self.backbone(self.adapter(x))
        if self.residual:
            out = out + self.mean_pose.unsqueeze(0)
        return out


import numpy as np  # noqa: E402  (放在类定义之后以免上方 import 顺序混乱)


if __name__ == "__main__":
    m = AX210WiFlowOfficial()
    rep = load_official_weights(m.backbone)
    print("官方权重加载:", rep)
    print("参数量 %.2fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
    x = torch.randn(2, 192, 20)
    print("前向输出:", tuple(m(x).shape))
