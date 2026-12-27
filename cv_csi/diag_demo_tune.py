"""调演示版阈值: 查看候选段落在不同阈值下的动作可见性."""
import os.path as osp
import numpy as np
import make_setting1_v4_v7_videos as MV

RES = r'D:\WiFi-CSI\results'
SEGV4 = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '1sit_2.npz',
         '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
         '1left_and_right_walk3.npz', '2stand_1.npz']
SEGV7 = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
         '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
         '1left_and_right_walk3.npz', '2stand_1.npz']


def main():
    work = MV.build_work()
    D4, D6, D7 = work['D4'], work['D6'], work['D7']
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    pa4, pa6, pa7 = MV._pa_full(D4), MV._pa_full(D6), MV._pa_full(D7)
    f = D4['f']

    def vis(P, fh):
        ii = np.flatnonzero(f == fh); ii = ii[np.argsort(D4['e'][ii])]
        sj = int(D4['s'][ii[0]]); stand = rest[(sj, 'stand')]
        dev = np.linalg.norm(P[ii] - stand[None], axis=-1).max(1)
        return float((dev > 0.03).mean()), float(dev.max())

    print('=== v4 demo: thr in (0.03,0.05,0.08,0.10) ===')
    for th in (0.03, 0.05, 0.08, 0.10):
        P4b, n4b, a4b, _ = MV.decode_full(D4, pa4, 'box', 21, 'pa_weight', 0.3, th, 'lie_only', tpl, rest)
        P6, n6, a6, _ = MV.decode_full(D6, pa6, 'box', 21, 'pa_weight', 0.3, th, 'action', tpl, rest)
        P = 0.95 * (0.7 * P4b + 0.3 * P6) + 0.05 * work['PA_full']
        print('thr %.2f: ' % th + ' | '.join(
            '%s %.2f/%.2f' % (fh.split('_')[1][:4] if False else fh.replace('.npz', ''),
                              *vis(P, fh)) for fh in SEGV4))
    print('\n=== v7 demo (gate=v7 pa gauss31): thr in (0.05,0.08,0.10,0.15) ===')
    for th in (0.05, 0.08, 0.10, 0.15):
        PA, nA, aA, _ = MV.decode_full(D4, pa7, 'gauss', 31, 'p12_mean', 0.3, th, 'action', tpl, rest)
        PB, nB, aB, _ = MV.decode_full(D7, pa7, 'gauss', 31, 'p12_paw', 0.15, th, 'action', tpl, rest)
        P = 0.6 * PA + 0.4 * PB
        print('thr %.2f: ' % th + ' | '.join(
            '%s %.2f/%.2f' % (fh.replace('.npz', ''), *vis(P, fh)) for fh in SEGV7))


if __name__ == '__main__':
    main()
