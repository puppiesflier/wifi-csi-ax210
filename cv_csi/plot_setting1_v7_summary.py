"""Setting 1 v7 优化对比图 (test 653 窗)."""
import os.path as osp

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES = r'D:\WiFi-CSI\results'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    rows = [
        ('mean-pose', .8320, .0301, 34.23, .000, .159),
        ('A组回归', .8080, .0300, 24.54, .564, .513),
        ('v1模板融合', .8462, .0252, 23.96, .510, .448),
        ('v3模板', .8609, .0238, 22.94, .477, .394),
        ('v3融合', .8654, .0230, 22.48, .494, .441),
        ('v4核心帧模板', .8714, .0229, 19.16, .627, .504),
        ('v4b回退模板', .8941, .0205, 20.19, .559, .463),
        ('v6文件相对特征', .8823, .0230, 18.18, .664, .568),
        ('v4最终集成融合', .8984, .0195, 19.46, .577, .546),
        ('v4-p12解码', .9020, .0188, 18.85, .501, .462),
        ('v7-p12解码', .8999, .0194, 17.48, .560, .531),
        ('v7最终(w=0.4)', .9033, .0187, 18.65, .523, .491),
    ]
    names = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.6))
    colors = ['#90a4ae', '#1565c0', '#5c6bc0', '#6a1b9a', '#8e24aa',
              '#ef6c00', '#e65100', '#2e7d32', '#c62828', '#ad1457', '#00838f', '#4527a0']
    for ax, (idx, title, fmt) in zip(axes, (
            (1, 'PCK@20 (越高越好) ↑', '%.4f'), (2, 'MPJPE (越低越好) ↓', '%.4f'),
            (3, '活跃角误差 ° (越低越好) ↓', '%.2f'),
            (4, '活跃关节 PCK E3 ↑', '%.3f'))):
        vals = [r[idx] for r in rows]
        bars = ax.barh(names[::-1], vals[::-1], color=colors[:len(rows)][::-1])
        for bi, v in zip(bars, vals[::-1]):
            ax.text(v + (max(vals) * 0.01), bi.get_y() + bi.get_height() / 2,
                    fmt % v, va='center', fontsize=8)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.grid(axis='x', alpha=.3)
    fig.suptitle('Setting 1 (官方随机文件 70/15/15) 优化历程 — test 653 窗', fontsize=14)
    fig.tight_layout()
    out = osp.join(RES, 'Setting1v7优化_对比图.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main()
