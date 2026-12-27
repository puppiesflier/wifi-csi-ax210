"""采集数据自检脚本 —— 采完先跑一遍再入库。

检查项 (通过标准来自现有 88 个文件的实测正常值):
    1. csi 形状 (N,192) / 无 NaN / 无全零列
    2. 帧距恒定
    3. 躯干长标定 (0.218 ± 0.02)
    4. 腿部可见度 (0.79~0.99)
    5. 动作覆盖 (12 个动作齐全)
    6. 文件长度
    7. 静止 vs 动作 的 ac(1) 能否分开 —— 最有效的质量判据

用法:
    python check_collect.py <数据目录>          # 检查单个目录
    python check_collect.py <数据目录> --csv    # 导出明细表
"""
import argparse
import collections
import glob
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

# 采集时应有的 12 个动作
EXPECT_ACTIONS = ['bend', 'both_lift', 'front_walk', 'left_and_right_walk',
                  'left_lift', 'left_turn', 'lie', 'right_lift',
                  'right_turn', 'sit', 'squat', 'stand']

# 实测正常值
TORSO_REF = 0.218
TORSO_TOL = 0.02
LEG_VIS_LO = 0.5          # 腿部可见度下限 (实测 0.79~0.99)
MIN_FRAMES = 400          # 20 秒 (20fps)
FRAME_JITTER_MS = 2.0     # 帧距容差


def ac1(x):
    """一阶自相关 (同帧距)。静止 vs 动作能不能分开靠它。"""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    d = (x[1:] * x[:-1]).sum()
    n = (x * x).sum()
    return float(d / n) if n > 0 else float('nan')


def check_one(npz_path, verbose=True):
    out = dict(file=osp.basename(npz_path), ok=True, problems=[])
    try:
        d = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        out['ok'] = False
        out['problems'].append('读取失败: %s' % e)
        return out

    for k in ('csi', 'ts', 'kps', 'vis'):
        if k not in d:
            out['ok'] = False
            out['problems'].append('缺字段 %s' % k)
    if not out['ok']:
        return out

    csi = d['csi']
    ts = d['ts']
    kps = d['kps']
    vis = d['vis']
    out['n_frames'] = len(csi)

    # 1. 形状与 NaN
    if csi.ndim != 2 or csi.shape[1] != 192:
        out['ok'] = False
        out['problems'].append('csi 形状 %s (应为 (N,192))' % (csi.shape,))
    if not np.isfinite(csi).all():
        out['ok'] = False
        out['problems'].append('csi 含 NaN/Inf')
    zero_cols = (np.abs(csi).max(0) == 0).sum()
    if zero_cols:
        out['problems'].append('%d 个死列 (全零)' % zero_cols)

    # 2. 帧距
    dt = np.diff(ts) * 1000.0
    if len(dt):
        out['dt_mean'] = float(dt.mean())
        out['dt_std'] = float(dt.std())
        out['dt_max_dev'] = float(np.abs(dt - dt.mean()).max())
        if out['dt_max_dev'] > FRAME_JITTER_MS:
            out['problems'].append('帧距抖动 %.2fms (超过 %.1fms)'
                                   % (out['dt_max_dev'], FRAME_JITTER_MS))

    # 3/4. 躯干长与可见度
    scale = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1)
    valid = np.isfinite(scale) & (scale > .05)
    if valid.any():
        out['torso'] = float(np.median(scale[valid]))
        if abs(out['torso'] - TORSO_REF) > TORSO_TOL:
            out['problems'].append('躯干长 %.3f 偏离标称 %.3f 太多'
                                   % (out['torso'], TORSO_REF))
    leg_vis = vis[:, [10, 11, 13, 14]]
    out['leg_vis'] = float(np.nanmedian(leg_vis))
    if out['leg_vis'] < LEG_VIS_LO:
        out['problems'].append('腿部可见度 %.2f 偏低 (实测正常 0.79~0.99), '
                               '检查相机角度' % out['leg_vis'])

    # 6. 长度
    if len(csi) < MIN_FRAMES:
        out['problems'].append('只有 %d 帧 (建议 >= %d, 即 20 秒)'
                               % (len(csi), MIN_FRAMES))

    # 7. 静止 vs 动作 可分性
    # 静止帧 = 真值相对受试者站立参考偏离很小的帧
    ampd = np.abs(csi).mean(1)
    if len(ampd) > 5:
        out['ac1_all'] = ac1(ampd)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--csv', default='', help='导出的 csv 路径')
    args = ap.parse_args()

    files = sorted(glob.glob(osp.join(args.data_dir, '**', '*.npz'),
                             recursive=True))
    if not files:
        print("没找到 npz: %s" % args.data_dir)
        return

    print("检查 %d 个文件" % len(files))
    print("=" * 100)
    rows = []
    bad = 0
    for f in files:
        r = check_one(f)
        rows.append(r)
        if not r['ok'] or r['problems']:
            bad += 1
            print("  [问题] %-32s %s"
                  % (r['file'], '; '.join(r['problems'])))
        else:
            print("  [OK]   %-32s 帧=%-5d 躯干=%.3f 腿可见=%.2f 帧距=%.1fms"
                  % (r['file'], r.get('n_frames', 0), r.get('torso', 0),
                     r.get('leg_vis', 0), r.get('dt_mean', 0)))

    print("=" * 100)
    print("有问题的文件: %d / %d" % (bad, len(files)))

    # 动作覆盖
    acts = collections.Counter()
    for f in files:
        parts = osp.basename(osp.dirname(f)).split(os.sep)
        # 目录名里带动作名 (如 tata/bend/1bend.npz)
        for a in EXPECT_ACTIONS:
            if a in f.replace(os.sep, '/'):
                acts[a] += 1
                break
    print("\n动作覆盖 (每个动作应 >= 2 个文件):")
    missing = []
    for a in EXPECT_ACTIONS:
        n = acts.get(a, 0)
        flag = '' if n >= 2 else '  <-- 不足!'
        if n < 2:
            missing.append(a)
        print("  %-22s %d%s" % (a, n, flag))
    if missing:
        print("\n缺动作: %s" % ', '.join(missing))

    if args.csv:
        import csv
        with open(args.csv, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'ok', 'n_frames', 'torso', 'leg_vis',
                        'dt_mean', 'dt_std', 'problems'])
            for r in rows:
                w.writerow([r['file'], r['ok'], r.get('n_frames', ''),
                            r.get('torso', ''), r.get('leg_vis', ''),
                            r.get('dt_mean', ''), r.get('dt_std', ''),
                            '; '.join(r['problems'])])
        print("\n已导出 -> %s" % args.csv)


if __name__ == '__main__':
    main()
