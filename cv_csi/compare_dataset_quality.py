"""对比两组采集数据 (旧 tata vs 新重采 new_tata) 的数据质量。

对比项 (全部逐文件算, 再按数据集汇总):
    规模     文件数 / 受试者 / 动作覆盖
    长度     帧数、时长
    时基     帧距均值 / 帧距 std / 最大抖动
    标签     躯干长、腿部可见度、kps 有限值比例
    CSI      幅度均值、逐通道波动(std)、死列数
    可分性   静止文件 ac(1) vs 动作文件 ac(1) (越大差异 = 信号越能反映动作)
    动作幅度 真值相对各自站立参考的 p50 / p90 偏离 (角度越大 = 动作做得越足)
"""
import collections
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T  # noqa: E402


def ac1(x):
    x = np.asarray(x, np.float64)
    x = x - x.mean()
    n = (x * x).sum()
    return float((x[1:] * x[:-1]).sum() / n) if n > 0 else float('nan')


def summarize(tag, data_dir):
    recs = T.load_records(data_dir)
    ref = T.standing_ref_poses(recs)
    rows = []
    for r in recs:
        csi = r['csi']
        ts = r['ts']
        kps = r['kps']
        vis = r['vis']
        dt = np.diff(ts) * 1000.0
        ampd = np.abs(csi).mean(1)
        torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1)
        ok_t = np.isfinite(torso) & (torso > .05)
        dev = np.linalg.norm(kps - ref[int(r['subject'])], axis=-1)
        dev = dev[np.isfinite(dev)]
        rows.append(dict(
            action=r['action'], subject=int(r['subject']),
            frames=len(ts), dur=float(ts[-1] - ts[0]),
            dt_mean=float(dt.mean()), dt_std=float(dt.std()),
            dt_dev=float(np.abs(dt - dt.mean()).max()),
            torso=float(np.median(torso[ok_t])) if ok_t.any() else np.nan,
            leg_vis=float(np.nanmedian(vis[:, [10, 11, 13, 14]])),
            vis_mean=float(np.nanmean(vis)),
            finite_kps=float(np.isfinite(kps).mean()),
            dead_cols=int((np.abs(csi).max(0) == 0).sum()),
            csi_amp=float(np.mean(np.abs(csi))),
            csi_std=float(np.mean(np.std(csi, axis=0))),
            ac1=ac1(ampd),
            dev_p50=float(np.percentile(dev, 50)) if len(dev) else np.nan,
            dev_p90=float(np.percentile(dev, 90)) if len(dev) else np.nan,
        ))

    def gm(k, sel=None):
        v = [r[k] for r in rows if (sel is None or sel(r)) and np.isfinite(r[k])]
        return float(np.mean(v)) if v else float('nan')

    def gmed(k, sel=None):
        v = [r[k] for r in rows if (sel is None or sel(r)) and np.isfinite(r[k])]
        return float(np.median(v)) if v else float('nan')

    st = lambda r: r['action'] == 'stand'
    ac = lambda r: r['action'] != 'stand'
    acts = collections.Counter(r['action'] for r in rows)
    subj = collections.Counter(r['subject'] for r in rows)
    print('=' * 100)
    print('%s   目录: %s' % (tag, data_dir))
    print('=' * 100)
    print('  文件数 %d | 受试者 %d (%s) | 动作种类 %d'
          % (len(rows), len(subj), dict(subj), len(acts)))
    miss = [a for a in ['bend', 'both_lift', 'front_walk', 'left_and_right_walk',
                        'left_lift', 'left_turn', 'lie', 'right_lift',
                        'right_turn', 'sit', 'squat', 'stand'] if a not in acts]
    print('  缺动作: %s' % (miss or '无'))
    print('  %-28s %14s %14s' % ('指标', tag, ''))
    for name, val in [
        ('帧数 均值(中位)', '%7.1f (%d)' % (gm('frames'), int(gmed('frames')))),
        ('时长(s) 均值(中位)', '%7.2f (%d)' % (gm('dur'), int(gmed('dur')))),
        ('帧距 均值 ms', '%10.2f' % gm('dt_mean')),
        ('帧距 std ms', '%10.3f' % gm('dt_std')),
        ('帧距 最大抖动 ms', '%10.3f' % gm('dt_dev')),
        ('躯干长', '%10.4f' % gm('torso')),
        ('腿部可见度 中位', '%10.3f' % gm('leg_vis')),
        ('所有关节可见度', '%10.3f' % gm('vis_mean')),
        ('kps 有限值比例', '%10.4f' % gm('finite_kps')),
        ('死列数', '%10.1f' % gm('dead_cols')),
        ('CSI 幅度均值', '%10.2f' % gm('csi_amp')),
        ('CSI 逐通道 std', '%10.3f' % gm('csi_std')),
        ('ac1 静止文件(均)', '%10.3f' % gm('ac1', st)),
        ('ac1 动作文件(均)', '%10.3f' % gm('ac1', ac)),
        ('ac1 动作-静止 差', '%10.3f' % (gm('ac1', ac) - gm('ac1', st))),
        ('真值偏离 p50', '%10.4f' % gm('dev_p50')),
        ('真值偏离 p90', '%10.4f' % gm('dev_p90')),
    ]:
        print('    %-26s %s' % (name, val))
    # 逐受试者动作幅度
    print('  逐受试者真值偏离 p50 / p90:')
    for s in sorted(subj):
        rs = [r for r in rows if r['subject'] == s]
        print('    受试者%d: p50 %.4f  p90 %.4f  (文件 %d)'
              % (s, float(np.mean([r['dev_p50'] for r in rs])),
                 float(np.mean([r['dev_p90'] for r in rs])), len(rs)))
    return rows


def main():
    summarize('旧数据 tata', r'D:\WiFi-CSI\cv_csi\tata')
    print()
    summarize('新重采 new_tata', r'D:\WiFi-CSI\cv_csi\new_tata')


if __name__ == '__main__':
    main()
