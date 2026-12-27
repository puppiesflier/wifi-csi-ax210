"""诊断演示版视频的门控阈值: 各文件 pa 分布与开启比例."""
import os.path as osp
import numpy as np

RES = r'D:\WiFi-CSI\results'
SEG = ['1both_lift_1.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
       '3squat_3.npz', '3right_lift_2.npz', '2lie1.npz',
       '1left_and_right_walk3.npz', '2stand_1.npz']


def smooth_file(prob, fs, es, k, gauss=False):
    out = np.empty_like(prob)
    half = k // 2
    if gauss:
        sigma = max(k / 4.0, 1e-6)
        xs = np.arange(-half, half + 1)
        w = np.exp(-0.5 * (xs / sigma) ** 2)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        oo = ii[np.argsort(es[ii])]
        p = prob[oo]; n = len(p); o = np.empty_like(p)
        if gauss:
            for i in range(n):
                lo = max(0, i - half); hi = min(n, i + half + 1)
                ww = w[lo - i + half:hi - i + half]
                o[i] = (p[lo:hi] * ww).sum() / ww.sum()
        else:
            cs = np.concatenate([[0.0], np.cumsum(p)])
            for i in range(n):
                lo = max(0, i - half); hi = min(n, i + half + 1)
                o[i] = (cs[hi] - cs[lo]) / (hi - lo)
        out[oo] = o
    return out


def main():
    Ds = {}
    for tag in ('v4', 'v6', 'v7'):
        z = {k: v for k, v in np.load(osp.join(RES, 'setting1_%s_test_probs.npz' % tag),
                                      allow_pickle=True).items()}
        Ds[tag] = z
    f_all, e_all, s_all, y_all = Ds['v4']['f'], Ds['v4']['e'], Ds['v4']['s'], Ds['v4']['y']
    def pa_full(tag):
        z = Ds[tag]; out = np.zeros(len(f_all))
        for sj in (1, 2, 3):
            mk = np.flatnonzero(s_all == sj); out[mk] = z['pa_%d' % sj]
        return out
    pa = {t: pa_full(t) for t in ('v4', 'v6', 'v7')}
    for fh in SEG:
        mk = np.flatnonzero(f_all == fh); es, fs = e_all[mk], f_all[mk]
        print('%-26s gt=%-20s' % (fh, str(y_all[mk][0])))
        for nm, arr, gauss, k in (('v4 box21', pa['v4'], False, 21),
                                  ('v6 box21', pa['v6'], False, 21),
                                  ('v6 gauss31', pa['v6'], True, 31),
                                  ('v7 gauss31', pa['v7'], True, 31)):
            ps = smooth_file(arr[mk], fs, es, k, gauss)
            fr = {th: 100 * (ps > th).mean() for th in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)}
            print('    %-11s max %.2f q90 %.2f mean %.3f | >.05 %.0f%% >.10 %.0f%% >.15 %.0f%% >.20 %.0f%% >.25 %.0f%%' % (
                nm, ps.max(), np.quantile(ps, .9), ps.mean(),
                fr[0.05], fr[0.1], fr[0.15], fr[0.2], fr[0.25]))


if __name__ == '__main__':
    main()
