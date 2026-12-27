"""Setting 1 v7 诊断 (续): walk 动作语义/特征可分性/活跃分数时间剖面."""
import os.path as osp
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}

    # walk 类文件: 骨架运动语义 (髋中心轨迹范围, 步频)
    print('== 骨架运动特征 per file (walk 相关) ==')
    for r in recs:
        if r['action'] not in ('left_and_right_walk', 'front_walk', 'left_turn', 'right_turn'):
            continue
        k = r['kps']; hip = k[:, :, :].mean(1)  # (T,2)
        cx = hip[:, 0]; cy = hip[:, 1]
        # 步频: 踝 x 差的 FFT 主峰
        ax = k[:, 11, 0] - k[:, 12, 0]
        ax = ax - ax.mean()
        F = np.abs(np.fft.rfft(ax * np.hanning(len(ax))))
        freqs = np.fft.rfftfreq(len(ax), d=1 / 20.0)
        lo = (freqs > 0.3) & (freqs < 4.0)
        pk = freqs[lo][F[lo].argmax()] if lo.any() else 0
        print('  %-28s s%d T=%3d cx[%.2f,%.2f] cy[%.2f,%.2f] ankleFFTpk=%.2fHz' % (
            r['file'], r['subject'], len(k), cx.min(), cx.max(), cy.min(), cy.max(), pk))

    # 文件级 CSI 基线统计 (mean amp 的均值/标准差)
    print('\n== 文件级 CSI 基线 (|csi| mean per file) ==')
    for r in recs:
        a = np.abs(r['csi'])
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        print('  %-28s s%d act=%-20s ampmean %.2f ampstd %.2f cm %.2f' % (
            r['file'], r['subject'], r['action'], a.mean(), a.std(), cm.mean()))

    # 逐文件概率/预测 (v4 test probs 与 v6)
    for tag in ('v4', 'v6'):
        if tag == 'v4':
            D = V3.load_probs(osp.join(RES, 'setting1_v4_test_probs.npz'))
        else:
            D = V3.load_probs(osp.join(RES, 'setting1_v6_test_probs.npz'))
        f, e, s, y = D['f'], D['e'], D['s'], D['y']
        n = len(f)
        pa_all = np.zeros(n); p11_all = {sj: None for sj in (1, 2, 3)}
        acts_by_sj = {}
        for sj in (1, 2, 3):
            mk = np.flatnonzero(s == sj)
            pa_all[mk] = D['pa_%d' % sj]
            p11_all[sj] = np.zeros((n, D['p11_%d' % sj].shape[1]))
            p11_all[sj][mk] = D['p11_%d' % sj]
            acts_by_sj[sj] = [str(x) for x in D['acts11_%d' % sj]]
        print('\n== %s test 逐文件 per-window 预测 ==' % tag)
        for fh in sorted(np.unique(f).tolist()):
            m = (f == fh); sj = int(s[m][0])
            pa = pa_all[m]; p11 = p11_all[sj][m]
            acts = acts_by_sj[sj]
            cls = p11.argmax(1)
            top = Counter([acts[i] for i in cls]).most_common(3)
            print('  %-28s gt=%-20s pa(mean %.3f q10 %.3f q90 %.3f) per-win %s' % (
                fh, str(y[m][0]), pa.mean(), np.quantile(pa, .1), np.quantile(pa, .9),
                [(k, v) for k, v in top]))
        print('  -- 文件级聚合 top3 (%s) --' % tag)
        for fh in sorted(np.unique(f).tolist()):
            m = (f == fh); sj = int(s[m][0])
            p11 = p11_all[sj][m]; pa = pa_all[m]
            acts = acts_by_sj[sj]
            pv = p11.mean(0)
            pw = (p11 * pa[:, None]).sum(0); pw = pw / max(pw.sum(), 1e-9)
            o = np.argsort(pv)[::-1][:3]
            ow = np.argsort(pw)[::-1][:3]
            print('    %-28s gt=%-20s mean[%s] pawn[%s]' % (
                fh, str(y[m][0]),
                ' '.join('%s:%.2f' % (acts[i], pv[i]) for i in o),
                ' '.join('%s:%.2f' % (acts[i], pw[i]) for i in ow)))


if __name__ == '__main__':
    main()
