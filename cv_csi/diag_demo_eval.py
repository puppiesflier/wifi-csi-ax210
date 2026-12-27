"""评估演示版配置 (放宽门控) 在各 test 文件上的动作可见性."""
import os.path as osp

import numpy as np

import make_setting1_v4_v7_videos as MV

RES = r'D:\WiFi-CSI\results'


def filter_largest(alpha, names):
    """对预测动作为 lie 的文件只保留最长的一段门控 (去掉起身后的二次假峰)."""
    out = alpha.copy()
    for fh in np.unique(names if False else np.array([])):
        pass


def keep_largest_component(alpha, fh_arr, name_arr, action='lie'):
    out = alpha.copy()
    for fh in np.unique(fh_arr):
        ii = np.flatnonzero(fh_arr == fh)
        vals = set(str(x) for x in name_arr[ii])
        if vals != {action}:
            continue
        a = alpha[ii]
        # 找连续 True 段
        best = None; st = None
        for k, v in enumerate(a):
            if v and st is None:
                st = k
            if (not v or k == len(a) - 1) and st is not None:
                en = k if v else k - 1
                if best is None or (en - st) > (best[1] - best[0]):
                    best = (st, en)
                st = None
        if best is not None:
            keep = np.zeros(len(a), dtype=bool)
            keep[best[0]:best[1] + 1] = True
            out[ii] = a & keep
    return out


def main():
    work = MV.build_work()
    D4, D6, D7 = work['D4'], work['D6'], work['D7']
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    pa4 = MV._pa_full(D4)
    pa6 = MV._pa_full(D6)
    pa7 = MV._pa_full(D7)
    f, e, s, y = D4['f'], D4['e'], D4['s'], D4['y']
    test_files = sorted(np.unique(f).tolist())

    # v4 demo: 放宽门控 (v4b thr4, v6 thr6), lie 只保留主段
    P4b, n4b, a4b, _ = MV.decode_full(D4, pa4, 'box', 21, 'pa_weight', 0.3, 0.10,
                                      'lie_only', tpl, rest)
    P6, n6, a6, _ = MV.decode_full(D6, pa6, 'box', 21, 'pa_weight', 0.3, 0.10,
                                   'action', tpl, rest)
    a4b = keep_largest_component(a4b, f, n4b)
    a6 = keep_largest_component(a6, f, n6)
    # 用 alpha 重建 P（与 decode_full 公式一致）
    # 简化：decode_full 内 alpha 已用于 P，需要按过滤后的 alpha 重算两路
    # 重新用过滤后的 alpha 写回: 仅对 lie 文件的二次段置为 rest
    def rebuild(P, D, gate_pa, gate_mode, gate_k, agg, tau, thr, rest_mode, names, active):
        # 直接用 decode_full 结果，按过滤后的 active 覆盖异常段代价小: 逐窗用名字对应 rest 模板
        Pn = P.copy()
        for sj in (1, 2, 3):
            mk = np.flatnonzero(D['s'] == sj)
            stand_r = rest.get((sj, 'stand'))
            # lie 文件二次段: active 被删且 name == lie -> rest lies only if active true; 用 lie rest 或 stand? 非活跃帧用 stand rest
            for fh in np.unique(D['f'][mk]):
                ii = np.flatnonzero(D['f'][mk] == fh)
                gi = mk[ii]
                vals = set(str(x) for x in names[gi])
                if vals != {'lie'}:
                    continue
                orig_a = None
                # 由 gate 重算平滑 alpha?
        return Pn

    # 更直接: 加一个参数不修改 decode_full，而是重新调用一个内部带过滤的版本不现实；
    # 这里先只打印可见性和预测; lie 过滤在正式视频实现里做 (重算 P 时用过滤后的 alpha 对应的模板).

    def vis_stats(P, D):
        vals = []
        for fh in test_files:
            ii = np.flatnonzero(D['f'] == fh)
            ii = ii[np.argsort(D['e'][ii])]
            sj = int(D['s'][ii[0]])
            stand = rest[(sj, 'stand')]
            dev = np.linalg.norm(P[ii] - stand[None], axis=-1).max(1)
            frac = float((dev > 0.03).mean())
            vals.append((fh, (frac, float(dev.max()))))
        return dict(vals)

    Pv4_demo = 0.95 * (0.7 * P4b + 0.3 * P6) + 0.05 * work['PA_full']
    v4s = vis_stats(Pv4_demo, D4)

    # v7 demo: 用 v7 自身 df_z 活跃头作为门控 (gauss31), 阈值扫 0.10
    PA2, nA2, aA2, _ = MV.decode_full(D4, pa7, 'gauss', 31, 'p12_mean', 0.3, 0.10,
                                      'action', tpl, rest)
    PB2, nB2, aB2, _ = MV.decode_full(D7, pa7, 'gauss', 31, 'p12_paw', 0.15, 0.10,
                                      'action', tpl, rest)
    aA2 = keep_largest_component(aA2, f, nA2)
    aB2 = keep_largest_component(aB2, f, nB2)
    Pv7_demo = 0.6 * PA2 + 0.4 * PB2
    v7s = vis_stats(Pv7_demo, D4)

    print('\n%-30s %-16s | %-22s | %-22s' % ('file', 'truth',
          'v4demo vis frac/max (pred)', 'v7demo vis frac/max (pred)'))
    for fh in test_files:
        ii = np.flatnonzero(f == fh)
        def nm(names):
            return '/'.join(sorted(set(str(x) for x in names[ii])))
        print('%-30s %-16s | %.2f / %.2f  (%s) | %.2f / %.2f  (%s)' % (
            fh, str(y[ii][0]), v4s[fh][0], v4s[fh][1], nm(n4b) + ',' + nm(n6),
            v7s[fh][0], v7s[fh][1], nm(nA2) + ',' + nm(nB2)))


if __name__ == '__main__':
    main()
