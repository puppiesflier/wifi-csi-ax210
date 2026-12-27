"""检查 v9 演示版 9 个代表文件的动作判定与门控覆盖."""
import os.path as osp
import numpy as np

import make_setting1_v4_v7_videos as MV
import make_setting1_v4_v7_demo_videos as MD

RES = r'D:\WiFi-CSI\results'
FILES = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '1sit_2.npz',
         '3sit_1.npz', '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
         '1left_and_right_walk3.npz', '2stand_1.npz']


def main():
    D4 = MV.load_probs(osp.join(RES, 'setting1_v4_test_probs.npz'))
    D9 = MV.load_probs(osp.join(RES, 'setting1_v9_test_probs.npz'))
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    f, e, s = D9['f'], D9['e'], D9['s']
    pa9 = MV._pa_full(D9)
    for fh in FILES:
        ii = np.flatnonzero(f == fh); ii = ii[np.argsort(e[ii])]
        # gate intervals pa9 gauss31 at several thresholds
        ps = MV.smooth_file(pa9[ii], f[ii], e[ii], 31, gauss=True)
        es = e[ii]
        raw_acts = {}
        for tag, D, tau, thr in (('v4p', D4, 0.05, 0.05), ('v9p', D9, 0.05, 0.05),
                                  ('v9t15', D9, 0.15, 0.08)):
            # 用不清理的临时解码取动作名 (alpha_override 不为空时只用名字; 给全 False 掩码)
            zero = np.zeros(len(f), dtype=bool)
            _, n, _, _ = MD.decode_demo(D, pa9, 'gauss', 31, 'p12_mean', tau, thr,
                                        'action', tpl, rest, do_clean=False,
                                        alpha_override=zero)
            raw_acts[tag] = '/'.join(sorted(set(str(x) for x in n[ii])))
        fr = {th: 100 * float((ps > th).mean()) for th in (0.05, 0.08, 0.1, 0.15)}
        print('%-26s v4p=%-14s v9p=%-14s v9t15=%-14s | gate %.0f/%.0f/%.0f/%.0f%% max %.2f' % (
            fh, raw_acts['v4p'], raw_acts['v9p'], raw_acts['v9t15'],
            fr[0.05], fr[0.08], fr[0.1], fr[0.15], ps.max()))


if __name__ == '__main__':
    main()
