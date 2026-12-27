"""把"在动/静止"的预测画到时间轴上 —— 直接看趋势对不对。

这是给老师看"趋势识别"效果最直观的形式:
    每条录制一行, 上方是摄像头姿态算出的真值(在动段用色块), 下方是 CSI 预测
"""
import glob
import json
import os
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import font_manager

# 中文字体 (否则标签全是方框)
for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if osp.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=fp).get_name()]
        break
plt.rcParams['axes.unicode_minus'] = False

OUT = r"D:\WiFi-CSI\results\state_classification"
IMG = r"D:\WiFi-CSI\results\state_classification\trend_timeline.png"

z = np.load(osp.join(OUT, "timeline.npz"), allow_pickle=True)
dirs = z['dirs']
states = z['states']
n = len(dirs)
print("记录数 %d" % n)

fig, axes = plt.subplots(n, 1, figsize=(14, 2.0 * n), sharex=False)
if n == 1:
    axes = [axes]

for i in range(n):
    ax = axes[i]
    t = z['t_%d' % i]
    truem = z['truemov_%d' % i].astype(bool)
    predm = z['predmov_%d' % i].astype(bool)
    dur = t[-1] - t[0] if len(t) > 1 else 1.0

    # 真值: 在动段用色块
    for j in range(len(t)):
        if truem[j]:
            ax.axvspan(t[j], t[j] + 0.25, color='#2ca02c', alpha=.55, lw=0)
    # 预测: 在动段用色块 (半透明蓝)
    for j in range(len(t)):
        if predm[j]:
            ax.axvspan(t[j], t[j] + 0.25, color='#1f77b4', alpha=.45, lw=0)

    # 边界误差标注
    tp = int((truem & predm).sum())
    fp = int((~truem & predm).sum())
    fn = int((truem & ~predm).sum())
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    ax.set_ylabel("%s\nF1 %.2f" % (str(dirs[i]).replace("cv_", "")[:14], f1),
                  fontsize=7, rotation=0, ha="right", va="center")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(0, dur)
    ax.set_xticks([])

fig.suptitle("动作起止趋势识别: 绿=摄像头真值(在动), 蓝=CSI预测(在动)\n"
             "test=受试者3, 13 条整条录制, 窗口2秒/步长0.25秒", fontsize=11)
fig.legend(handles=[Patch(color='#2ca02c', alpha=.55, label='真值在动段'),
                    Patch(color='#1f77b4', alpha=.45, label='CSI预测在动段')],
           loc='lower center', ncol=2, fontsize=9)
fig.tight_layout(rect=[0, 0.03, 1, 0.96])
fig.savefig(IMG, dpi=130)
print("图 -> %s" % IMG)
