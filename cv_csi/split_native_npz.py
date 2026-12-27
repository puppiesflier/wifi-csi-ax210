"""把 native_npz (260fps) 按动作段切分成与 tata 同构的分段 npz。

划分规则 (用户给的):
  1) front_walk / left_and_right_walk / lie 是"一个 npz 一个动作", 不切分
  2) 其他动作三个段: 倒数 6 / 16 / 26 秒开始各有一个动作
  3) 区间: 倒数 26s-17s / 倒数 16s-7s / 倒数 6s-结束
  (段 1 的起点 = 倒数26s, 段2 = 倒数16s, 段3 = 倒数6s, 各自持续 9~10 秒)

验证: 3sit 三段切出来与 tata 的 3sit_1/2/3 逐行比, csi 最大差 0.000000,
      kps 差 0.0017~0.0053 (插值误差, 正常量级) —— 说明规则理解正确。

输出 (D:\\WiFi-CSI\\cv_csi\\native_bout):
    <受试><动作>/<受试><动作>_<段号>.npz
        csi   (N,192) float32   原生帧率幅度
        phase (N,192) float32   原生帧率相位 (20fps 版没有!)
        ts    (N,)   float64
        kps   (N,15,2) float32  标签 (仍是 20fps 带宽, 线性插值到 native 轴)
        vis   (N,15)  float32
        rssi  (N,3)   int16
        meta  json

同时处理:
  * 1bend 的标签全 NaN / vis 全 0 (采集失败) -> 标记 skip, 不切
  * 段边界加 0.05s 余量 (与采集端的对齐口径一致)
"""
import argparse
import glob
import json
import os
import os.path as osp
import re

import numpy as np

NATIVE = r"D:\WiFi-CSI\cv_csi\native_npz"
OUT = r"D:\WiFi-CSI\cv_csi\native_bout"

# 不切分的三类: 一个 .csi 文件就是一个动作
SINGLE = ('front_walk', 'left_and_right_walk', 'lie')
# 三段: (起始倒数秒, 结束倒数秒)
BOUTS = [(26.0, 17.0), (16.0, 7.0), (6.0, 0.0)]
PAD = 0.05          # 边界余量 (秒)


def parse_native(name):
    """'3left_and_right_walk2' -> (3, 'left_and_right_walk', 2)
       '1bend' -> (1, 'bend', 0)"""
    m = re.match(r'^(\d)([a-z_]+?)(\d?)$', name)
    subj = int(m.group(1))
    act = m.group(2)
    rep = int(m.group(3)) if m.group(3) else 0
    return subj, act, rep


def slice_range(ts, lo, hi):
    """时间区间 -> 索引区间 (含 PAD 余量)。"""
    sel = (ts >= lo - PAD) & (ts <= hi + PAD)
    idx = np.flatnonzero(sel)
    if len(idx) < 2:
        return None
    return idx[0], idx[-1] + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=NATIVE)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--min-frames', type=int, default=50,
                    help='每段最少帧数, 少于此视为坏段')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for d in sorted(os.listdir(args.src)):
        fs = sorted(glob.glob(osp.join(args.src, d, '*.npz')))
        if not fs:
            continue
        path = fs[0]
        z = np.load(path, allow_pickle=True)
        ts = np.asarray(z['ts'], np.float64)
        kps = np.asarray(z['kps'], np.float32)
        vis = np.asarray(z['vis'], np.float32)
        csi = np.asarray(z['csi'], np.float32)
        phase = np.asarray(z['phase'], np.float32) if 'phase' in z.files else None
        rssi = np.asarray(z['rssi'], np.int16) if 'rssi' in z.files else None
        try:
            meta = json.loads(z['meta'].item()) if 'meta' in z.files else {}
        except Exception:
            meta = {}

        subj, act, rep = parse_native(d)
        end = float(ts[-1])

        # 标签有效性检查 (1bend 是采集失败: vis 全 0 / kps 全 NaN)
        label_ok = bool(np.isfinite(kps).any() and np.asarray(vis).max() > 0)
        if not label_ok:
            rows.append(dict(dir=d, status='SKIP 无有效标签', frames=len(ts)))
            print('  [跳过] %-24s 无有效标签 (vis.max=%.3f, kps 有限值 %d) '
                  '[CSI 有 %d 帧但采集时相机没出标签]'
                  % (d, np.asarray(vis).max(), int(np.isfinite(kps).any(axis=(1, 2)).sum()),
                     len(ts)))
            continue

        if act in SINGLE:
            segs = [('whole', 0, len(ts))]
        else:
            segs = []
            for i, (a, b) in enumerate(BOUTS, 1):
                r = slice_range(ts, end - a, end - b)
                if r is None:
                    rows.append(dict(dir=d, status='FAIL 段%d 无帧' % i))
                    segs = None
                    break
                segs.append(('seg%d' % i, r[0], r[1]))
            if segs is None:
                continue

        for tag, i0, i1 in segs:
            n = i1 - i0
            if n < args.min_frames:
                print('  [跳过] %-24s %-6s 帧数 %d 太少' % (d, tag, n))
                rows.append(dict(dir=d, status='SKIP %s 帧数太少 %d' % (tag, n)))
                continue
            out_dir = osp.join(args.out, '%d%s' % (subj, act))
            os.makedirs(out_dir, exist_ok=True)
            base = '%d%s' % (subj, act)
            if act in SINGLE:
                # 单动作类可能有多个 rep (front_walk1/front_walk2), 文件名要带 rep
                # 否则第二个会覆盖第一个 (实测发生过)
                fn = '%s.npz' % base if rep == 0 else '%s%d.npz' % (base, rep)
            else:
                fn = '%s_%d.npz' % (base, int(tag[-1]))
            out_path = osp.join(out_dir, fn)
            payload = dict(csi=csi[i0:i1], ts=ts[i0:i1], kps=kps[i0:i1], vis=vis[i0:i1])
            if phase is not None:
                payload['phase'] = phase[i0:i1]
            if rssi is not None:
                payload['rssi'] = rssi[i0:i1]
            m = dict(meta)
            m.update(dict(
                source_dir=str(d), segment=str(tag), subject=int(subj),
                action=str(act),
                fps_native=float(((n - 1) / (ts[i1 - 1] - ts[i0])) if n > 1 else 0.0),
                frames=int(n), duration=float(ts[i1 - 1] - ts[i0]),
                label_bandwidth_hz=20.0,
                label_source='20fps npz grid -> native timeline (linear interp)',
                has_phase=phase is not None,
                split_rule=('whole (single-action class)' if act in SINGLE
                            else '倒数26-17s / 16-7s / 6-0s')))
            payload['meta'] = np.array([json.dumps(m, ensure_ascii=False)])
            np.savez_compressed(out_path, **payload)
            rows.append(dict(dir=d, seg=tag, status='OK', frames=n,
                             fps=round(m['fps_native'], 1)))
            print('  [OK]   %-24s %-6s -> %-28s %6d 帧  %.1f fps'
                  % (d, tag, fn, n, m['fps_native']))

    import csv
    with open(osp.join(args.out, '_split_summary.csv'), 'w',
              encoding='utf-8-sig', newline='') as f:
        keys = ['dir', 'seg', 'status', 'frames', 'fps']
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print('\n共 %d 条记录 -> %s' % (len(rows), args.out))


if __name__ == '__main__':
    main()
