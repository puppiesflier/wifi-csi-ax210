"""核对: legacy 与 cross 两个划分给出的架构排序为什么相反?

现象:
    legacy (train=受试1+2, val=受试1seen, test=受试3):
        dual_motion_combo  E3=0.3744  (3.07x)   <- 双分支最好
        native_ampdiff     E3=0.3427  (2.81x)
        amp_perlink        E3=0.3296  (2.70x)
    cross (train=受试1, val=受试2unseen, test=受试3):
        x_amp              E3=0.3866  (4.04x)   <- 纯 amp 单分支最好
        x_dual_ampdiff     E3=0.2824  (2.95x)
        x_native_ampdiff   E3=0.2096  (2.19x)

两种可能:
    H1 **选择效应**: legacy 的 val 是 seen 的受试者1, 所以按 val 选的 epoch
        恰好是"在受试者1 上拟合得最好"的 epoch —— 而跨人测试要的是泛化。
        于是 legacy 偏向"记忆能力强"的模型 (双分支参数多, 更容易记住训练集),
        cross 的 val 是 unseen, 选的是"泛化好"的 epoch。
        => 结论: **legacy 的排序不可信, cross 的才可信**
    H2 **训练数据量差异**: cross 只用 1 个人训练 (1100 窗口),
        legacy 用 2 个人 (1787 窗口)。双分支参数多, 1 个人训练时可能过拟合更严重。
        => 结论: 两者都对, 只是训练规模不同

怎么区分:
    在**同一个权重**上比较不同特征, 排除"选 epoch"的干扰。
    即: 用 cross 训练出来的权重 (x_amp / x_dual_ampdiff / x_native_ampdiff),
    各自都在 test=受试者3 上算 E3 —— 这已经是"同一划分同一test"了。
    差异只可能来自: 架构差异 + 选 epoch 差异。

    再加一个检验: 把三个模型的 **val 曲线**拿出来, 看 val 最优的 epoch
    与 test 最优的 epoch 是否一致 —— 如果 val(unseen) 与 test(unseen)
    相关性好, 说明选模型机制本身是好的, 差异来自架构。

    最后: 参数量对比 —— 如果双分支参数量远大于单分支, 1 人训练时
    过拟合解释 (H2) 就更可信。
"""
import csv
import glob
import json
import os.path as osp
import sys

import numpy as np

ROOT = r"D:\WiFi-CSI\results"


def load(name):
    p = osp.join(ROOT, name, 'metrics.json')
    if not osp.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def hist(name):
    p = osp.join(ROOT, name, 'history.csv')
    if not osp.exists(p):
        return None, None
    rows = list(csv.DictReader(open(p, encoding='utf-8-sig')))
    exc = np.array([float(r.get('val_pck_active', 'nan') or 'nan')
                    for r in rows])
    return rows, exc


def main():
    print("=" * 100)
    print("A. 参数量对比 (1 人训练时, 参数多的更容易过拟合)")
    print("=" * 100)
    import torch
    for name in ('wiflow_ax210_x_amp', 'wiflow_ax210_x_dual_ampdiff',
                 'wiflow_ax210_x_native_ampdiff',
                 'wiflow_ax210_amp_perlink', 'wiflow_ax210_dual_motion_combo'):
        p = osp.join(ROOT, name, 'best_pose_model.pth')
        if not osp.exists(p):
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        st = ck['state_dict']
        n = sum(v.numel() for v in st.values())
        print("  %-34s 参数量 %10s  (%.1f M)"
              % (name.replace('wiflow_ax210_', ''), format(n, ','), n / 1e6))

    print()
    print("=" * 100)
    print("B. cross 划分: val(unseen) 最优 epoch 与 test 表现的关系")
    print("=" * 100)
    print("  %-22s %6s %10s %10s %8s %8s"
          % ('实验', '选ep', 'val E3', 'test E3', '基线', '倍数'))
    print("  " + "-" * 80)
    for name in ('wiflow_ax210_x_amp', 'wiflow_ax210_x_dual_ampdiff',
                 'wiflow_ax210_x_native_ampdiff',
                 'wiflow_ax210_x_ampdiff_adapter'):
        m = load(name)
        if m is None:
            print("  %-22s  (未完成)" % name.replace('wiflow_ax210_', ''))
            continue
        rows, exc = hist(name)
        best_ep = m.get('best_epoch', 0)
        # 找 test 上 E3 最好的 epoch 是哪个 —— 需要每 epoch 的 test, 没存。
        # 只能用 val 曲线的形状来推断 val 本身是否稳定
        v = exc[np.isfinite(exc)]
        print("  %-22s %6d %10.4f %10.4f %8.4f %8.2f"
              % (name.replace('wiflow_ax210_', ''), best_ep,
                 v.max() if v.size else float('nan'),
                 m.get('test_excursion', {}).get('pck20_active', float('nan')),
                 m.get('baseline_excursion', {}).get('pck20_active', float('nan')),
                 m.get('test_excursion', {}).get('pck20_active', 0) /
                 max(m.get('baseline_excursion', {}).get('pck20_active', 1), 1e-9)))
        if v.size:
            last20 = v[-20:]
            print("  %-22s   val E3 后20ep: [%.4f, %.4f] 波动 %.4f  "
                  "(若波动 >> 选ep带来的差异, 说明 val 本身噪声大)"
                  % ('', last20.min(), last20.max(),
                     last20.max() - last20.min()))

    print()
    print("=" * 100)
    print("C. 同一划分下, test E3 与 val E3 的排序是否一致")
    print("=" * 100)
    names = [n for n in ('wiflow_ax210_x_amp', 'wiflow_ax210_x_dual_ampdiff',
                         'wiflow_ax210_x_native_ampdiff',
                         'wiflow_ax210_x_ampdiff_adapter') if load(n)]
    vs, ts = [], []
    for n in names:
        m = load(n)
        rows, exc = hist(n)
        v = exc[np.isfinite(exc)]
        vs.append(v.max() if v.size else np.nan)
        ts.append(m.get('test_excursion', {}).get('pck20_active', np.nan))
    vs, ts = np.array(vs), np.array(ts)
    ok = np.isfinite(vs) & np.isfinite(ts)
    if ok.sum() >= 3:
        print("  Pearson r = %.3f (n=%d)" % (np.corrcoef(vs[ok], ts[ok])[0, 1],
                                            ok.sum()))
        print("  val 排序:", " > ".join(
            "%s(%.3f)" % (names[i].replace('wiflow_ax210_x_', ''), vs[i])
            for i in np.argsort(-vs)))
        print("  test 排序:", " > ".join(
            "%s(%.3f)" % (names[i].replace('wiflow_ax210_x_', ''), ts[i])
            for i in np.argsort(-ts)))


if __name__ == '__main__':
    main()
