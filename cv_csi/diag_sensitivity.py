"""决定性实验: backbone 为何对输入完全不敏感?

观察: 真实CSI / 静态基线 / 时间打乱 三种输入, 输出几乎相同 (Δ≈0)。
可能原因:
  (1) BatchNorm 被冻结在 eval 模式, 用的是 Intel5300 数据的 running stats。
      我们的输入分布完全不同 -> 激活被压成常数 -> 输出与输入无关。
      官方 train_esp32.py 也冻结 BN, 但那里输入是 log1p 幅值(自然尺度),
      与预训练分布接近; 我们 winsor 后是零均值单位方差, 分布差太远。
  (2) 适配器 192->540 的线性插值破坏了链路结构, 分组卷积(groups=20)
      把不同物理链路混在一起。
  (3) 时间维池化把 40 帧抹平。

实验: 逐个打开/关闭, 直接测量 backbone 内部激活与输出的**输入敏感度**:
  敏感度 = ||f(真实输入) - f(静态输入)|| / ||f(真实输入) - f(平均输入)||
以及三种输入下最终 PCK@20 的差距。
"""
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from train_wiflow_ax210_v2 import (load_records, split_scheme_b, fit_preprocessing,
                                   mean_pose_for_mode, SeqDataset, predict, metric_summary,
                                   masked_loss, seed_all, SEED)
from wiflow_official import AX210WiFlowOfficial, load_official_weights

DATA = r"D:\WiFi-CSI\cv_csi\tata"


def bn_mode(model, mode):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if mode == "train":
                m.train()
            else:
                m.eval()


def sensitivity(model, ds, prep, kw):
    """测 backbone 对输入的敏感度。"""
    # 收集三类输入的第一个窗口
    ri, start, end = ds.samples[0]
    r = ds.records[ri]
    real = r['log'][start:end + 1]
    static = np.tile(r['baseline'], (end - start + 1, 1))
    perm = real[np.random.default_rng(0).permutation(len(real))]

    def prep_in(seg):
        s = (seg - prep['csi_mean']) / prep['csi_std']
        if kw['input_norm'] == 'winsor':
            mu = real.mean(axis=1, keepdims=True)
            sd = np.maximum(real.std(axis=1, keepdims=True), .01)
            s = (s - mu) / sd
        return torch.tensor(s.T.copy()[None], dtype=torch.float32)

    with torch.no_grad():
        o_real = model(prep_in(real)).numpy()[0]
        o_stat = model(prep_in(static)).numpy()[0]
        o_perm = model(prep_in(perm)).numpy()[0]
    d_rs = np.linalg.norm(o_real - o_stat)
    d_rp = np.linalg.norm(o_real - o_perm)
    # 中间层激活的敏感度
    with torch.no_grad():
        h_real = model.adapter(prep_in(real))
        h_stat = model.adapter(prep_in(static))
        h_real2 = model.backbone.tcn(h_real)
        h_stat2 = model.backbone.tcn(h_stat)
    act = np.linalg.norm(h_real2.numpy() - h_stat2.numpy())
    act_scale = np.linalg.norm(h_real2.numpy())
    return dict(out_real_static=d_rs, out_real_perm=d_rp,
                tcn_act_diff=act, tcn_act_scale=act_scale,
                rel=act / max(act_scale, 1e-9))


def main():
    records = load_records(DATA)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    prep = fit_preprocessing(train_recs)
    prep['mean_pose'] = mean_pose_for_mode(train_recs, "last", 2.0, 0.25, True)

    for input_norm in ("winsor", "train_channel_zscore"):
        kw = dict(input_norm=input_norm, label_mode="last")
        ds_tr = SeqDataset(train_recs, prep, 2.0, 0.25, True, **kw)
        ds_te = SeqDataset(test_recs, prep, 2.0, 0.25, True, **kw)
        print("=" * 78)
        print("输入归一化 = %s  (窗口 %d 帧)"
              % (input_norm, ds_tr.samples[0][2] - ds_tr.samples[0][1] + 1))
        print("=" * 78)

        for bn in ("eval", "train"):
            for residual in (False, True):
                seed_all(SEED)
                model = AX210WiFlowOfficial(dropout=0.3, residual=residual,
                                           mean_pose=prep['mean_pose'])
                load_official_weights(model.backbone)
                opt = torch.optim.AdamW([
                    dict(params=model.adapter.parameters(), lr=1e-3),
                    dict(params=model.backbone.parameters(), lr=1e-5)], weight_decay=1e-4)
                loader = torch.utils.data.DataLoader(
                    ds_tr, batch_size=64, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))
                for ep in range(1, 25):
                    model.train()
                    for p in model.backbone.parameters():
                        p.requires_grad_(ep > 2)
                    if ep <= 2:
                        model.backbone.eval()
                    bn_mode(model, bn if ep > 2 else "eval")
                    for x, y, mask, _ in loader:
                        opt.zero_grad(set_to_none=True)
                        masked_loss(model(x), y, mask).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                model.eval(); bn_mode(model, bn)
                sen = sensitivity(model, ds_te, prep, kw)
                pt, yt, mt = predict(model, ds_te)
                tm = metric_summary(pt, yt, mt)
                dss = SeqDataset(test_recs, prep, 2.0, 0.25, True, mode="static", **kw)
                pst, _, _ = predict(model, dss)
                tst = metric_summary(pst, yt, mt)
                print("  BN=%-5s 残差=%-5s | TCN激活相对差 %.4f | 输出 真实vs静态 %.5f | "
                      "PCK 模型 %.4f 静态 %.4f  Δ%+.4f"
                      % (bn, residual, sen['rel'], sen['out_real_static'],
                         tm['pck20'], tst['pck20'], tm['pck20'] - tst['pck20']), flush=True)
        print()


if __name__ == "__main__":
    main()
