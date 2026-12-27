"""诊断视频中"除躺下外几乎不动 / 躺下两次"的原因 (numpy-only)."""
import os
import os.path as osp

import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
SEG = ['1both_lift_1.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
       '3squat_3.npz', '3right_lift_2.npz', '2lie1.npz',
       '1left_and_right_walk3.npz', '2stand_1.npz']


def canon(y, vis):
    mask = (vis >= 0.5) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)
    torso = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (torso > .05)
    scale = np.where(anchors, .218 / np.maximum(torso, .05), 1.0).astype('float32')
    norm = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return norm, mask & anchors[:, None]


def smooth_file(prob, fs, es, k, gauss=False):
    prob = np.asarray(prob, float)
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


def intervals(mask, es):
    out = []; start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = es[i]
        if (not v or i == len(mask) - 1) and start is not None:
            end = es[i - 1] if not v else es[i]
            if end - start >= 10:
                out.append((int(start), int(end)))
            start = None
    return out


def main():
    # 路径映射
    path_map = {}
    for a in os.listdir(NEW):
        d = osp.join(NEW, a)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f in SEG:
                    path_map[f] = osp.join(d, f)
    D4 = {k: v for k, v in np.load(osp.join(RES, 'setting1_v4_test_probs.npz'),
                                   allow_pickle=True).items()}
    D6 = {k: v for k, v in np.load(osp.join(RES, 'setting1_v6_test_probs.npz'),
                                   allow_pickle=True).items()}
    f_all, e_all, s_all = D4['f'], D4['e'], D4['s']
    pa6 = np.zeros(len(f_all)); pa4 = np.zeros(len(f_all)); pawful = np.zeros(len(f_all))
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s_all == sj)
        pa6[mk] = D6['pa_%d' % sj]
        pa4[mk] = D4['pa_%d' % sj]
    print('%-26s act=%-20s  pa6(box21):mean/max  alpha>0.7 | pa6(gauss31) mean/max alpha>0.7 | pa4(box21) mean/max' % (
        'file', 'truth'))
    for fh in SEG:
        mk = np.flatnonzero(f_all == fh)
        fs, es = f_all[mk], e_all[mk]
        p6 = pa6[mk]; p4 = pa4[mk]
        p6b = smooth_file(p6, fs, es, 21, gauss=False)
        p6g = smooth_file(p6, fs, es, 31, gauss=True)
        p4b = smooth_file(p4, fs, es, 21, gauss=False)
        print('%-26s %-20s | %.3f/%.2f  %.1f%% | %.3f/%.2f  %.1f%% | %.3f/%.2f' % (
            fh, str(D4['y'][mk][0]),
            p6b.mean(), p6b.max(), 100 * (p6b > 0.7).mean(),
            p6g.mean(), p6g.max(), 100 * (p6g > 0.7).mean(),
            p4b.mean(), p4b.max()))
        if fh == '2lie1.npz':
            z = np.load(path_map[fh], allow_pickle=True)
            kps, mask = canon(np.asarray(z['kps'], 'float32'),
                              np.asarray(z['vis'], 'float32'))
            es_full = np.arange(19, len(kps))
            kp = kps[es_full]
            hs = np.abs(kp[:, 11, 0] - kp[:, 0, 0]) + np.abs(kp[:, 12, 0] - kp[:, 0, 0])
            # 身体水平跨度: 用四肢 x 范围近似
            xspan = kp[:, :, 0].max(1) - kp[:, :, 0].min(1)
            print('   2lie1 真值身体水平跨度 xspan>0.35 区间:', intervals(xspan > 0.35, es_full))
            print('   2lie1 hs>0.25 区间:', intervals(hs > 0.25, es_full))
            print('   2lie1 真值 xspan 每 20 帧:', [(int(e), round(float(xspan[i]), 2))
                                               for i, e in enumerate(es_full) if i % 20 == 0])
            print('   2lie1 pa6(gauss31) 每 20 帧:',
                  [(int(es[i]), round(float(p6g[i]), 2)) for i in range(len(es)) if i % 20 == 0])
    # 全测试集: 各动作 alpha 开启比例 (v7 门控 gauss v6 pa)
    print('\n全测试集 per-action 门控开启比例 (pa6 gauss31 > 0.7, 全窗口):')
    y_all = D4['y']
    for act in sorted(set(y_all.tolist())):
        mk = np.where(y_all == act)[0]
        fs, es = f_all[mk], e_all[mk]
        p6 = pa6[mk]
        # 逐受试者文件平滑
        pg = np.zeros(len(mk))
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            pg[ii] = smooth_file(p6[ii], fs[ii], es[ii], 31, gauss=True)
        print('  %-22s mean pa %.3f  alpha>0.7 %.1f%%' % (
            act, pg.mean(), 100 * (pg > 0.7).mean()))


if __name__ == '__main__':
    main()
