"""Setting 1 v7 诊断: CSI 运动能量与骨架偏离的时间对齐 (时延/相关性)."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    print('len checks:', set(len(r['csi']) - len(r['kps']) for r in recs))
    r0 = recs[0]
    print('keys ts/vis sample', r0['ts'][:5] if r0.get('ts') is not None else None,
          'csi', r0['csi'].shape, 'kps', r0['kps'].shape)
    lags = list(range(0, 41, 2)) + list(range(-40, 0, 2))
    all_lag_corr = {l: [] for l in lags}
    for r in recs:
        if r['action'] == 'stand':
            continue
        amp = np.abs(r['csi']).astype('float32')
        n = len(amp)
        # 帧级幅度差 (不额外平滑), 归一化
        ev = np.abs(np.diff(amp, axis=0)).mean(1)
        ev = np.concatenate([[ev[0]], ev])
        d = np.linalg.norm(r['kps'] - REF[r['subject']], axis=-1).max(1)
        # 平滑 3 帧
        k = 3
        ker = np.ones(k) / k
        ev_s = np.convolve(ev, ker, 'same'); d_s = np.convolve(d, ker, 'same')
        ev_z = (ev_s - ev_s.mean()) / max(ev_s.std(), 1e-9)
        d_z = (d_s - d_s.mean()) / max(d_s.std(), 1e-9)
        for l in lags:
            if l >= 0:
                a = ev_z[l:]; b = d_z[:n - l]
            else:
                a = ev_z[:n + l]; b = d_z[-l:]
            all_lag_corr[l].append(float((a * b).mean()))
    print('lag (frames; positive = CSI delayed? ev[t+l]~d[t]) mean corr:')
    for l in sorted(all_lag_corr):
        print('  lag %+3d: %.4f' % (l, np.mean(all_lag_corr[l])))
    # 检查 ts 字段含义/采样
    for rr in recs[:3]:
        ts = rr['ts']
        print(rr['file'], 'ts', np.asarray(ts).shape, np.asarray(ts)[:3],
              'dt', np.diff(np.asarray(ts)[:6]) if np.asarray(ts).ndim == 1 else '')
    # 骨架 d(t) 与 action 是否可能打印 pose_anchor_valid
    print('pose_anchor_valid mean', np.mean([np.mean(r['pose_anchor_valid']) if r.get('pose_anchor_valid') is not None else -1 for r in recs]))


if __name__ == '__main__':
    main()
