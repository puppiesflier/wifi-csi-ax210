"""诊断演示版视频: 抬手多次 / 右抬手没做的门控区间与动作判定."""
import os.path as osp
import numpy as np

import make_setting1_v4_v7_videos as MV
import make_setting1_v4_v7_demo_videos as MD

RES = r'D:\WiFi-CSI\results'
FILES = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '1sit_2.npz',
         '3sit_1.npz', '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
         '1left_and_right_walk3.npz', '2stand_1.npz']


def intervals(mask, es, minlen=3):
    out = []; st = None
    for i, v in enumerate(mask):
        if v and st is None:
            st = i
        if (not v or i == len(mask) - 1) and st is not None:
            en = i if v else i - 1
            if en - st + 1 >= minlen:
                out.append((int(es[st]), int(es[en])))
            st = None
    return out


def main():
    work = MV.build_work()
    D4, D6, D7 = work['D4'], work['D6'], work['D7']
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    pa4, pa6, pa7 = MV._pa_full(D4), MV._pa_full(D6), MV._pa_full(D7)
    f, e, s = D4['f'], D4['e'], D4['s']
    core = D7['core'].astype(int)
    print('== truth core intervals (e) ==')
    for fh in FILES:
        ii = np.flatnonzero(f == fh); ii = ii[np.argsort(e[ii])]
        print('  %-26s %s' % (fh, intervals(core[ii] > 0, e[ii])))
    print('\n== v4 demo (thr=0.05, tau=0.30) path gate intervals ==')
    P4b, n4b, a4b = MD.decode_demo(D4, pa4, 'box', 21, 'pa_weight', 0.3, 0.05, 'lie_only', tpl, rest)
    P6, n6, a6 = MD.decode_demo(D6, pa6, 'box', 21, 'pa_weight', 0.3, 0.05, 'action', tpl, rest)
    for fh in FILES:
        ii = np.flatnonzero(f == fh); ii = ii[np.argsort(e[ii])]
        print('  %-26s v4b %-24s %s | v6 %-22s %s' % (
            fh, sorted(set(str(x) for x in n4b[ii])), intervals(a4b[ii], e[ii]),
            sorted(set(str(x) for x in n6[ii])), intervals(a6[ii], e[ii])))
    print('\n== v7 demo (gate=v7 pa gauss31, thr=0.08, tau A .30 / B .15) ==')
    PA, nA, aA = MD.decode_demo(D4, pa7, 'gauss', 31, 'p12_mean', 0.3, 0.08, 'action', tpl, rest)
    PB, nB, aB = MD.decode_demo(D7, pa7, 'gauss', 31, 'p12_paw', 0.15, 0.08, 'action', tpl, rest)
    for fh in FILES:
        ii = np.flatnonzero(f == fh); ii = ii[np.argsort(e[ii])]
        print('  %-26s A %-22s %s | B %-22s %s' % (
            fh, sorted(set(str(x) for x in nA[ii])), intervals(aA[ii], e[ii]),
            sorted(set(str(x) for x in nB[ii])), intervals(aB[ii], e[ii])))
    # tau=0 时路径原始动作判定 (看右抬腿是否被 tau 回退成 stand)
    print('\n== 原始动作 (tau=0) ==')
    P4b0, n4b0, _ = MD.decode_demo(D4, pa4, 'box', 21, 'pa_weight', 0.0, 0.05, 'lie_only', tpl, rest)
    P60, n60, _ = MD.decode_demo(D6, pa6, 'box', 21, 'pa_weight', 0.0, 0.05, 'action', tpl, rest)
    PA0, nA0, _ = MD.decode_demo(D4, pa7, 'gauss', 31, 'p12_mean', 0.0, 0.08, 'action', tpl, rest)
    PB0, nB0, _ = MD.decode_demo(D7, pa7, 'gauss', 31, 'p12_paw', 0.0, 0.08, 'action', tpl, rest)
    for fh in FILES:
        ii = np.flatnonzero(f == fh)
        print('  %-26s v4b=%-18s v6=%-18s | A=%-18s B=%-18s' % (
            fh, sorted(set(str(x) for x in n4b0[ii])),
            sorted(set(str(x) for x in n60[ii])),
            sorted(set(str(x) for x in nA0[ii])),
            sorted(set(str(x) for x in nB0[ii]))))


if __name__ == '__main__':
    main()
