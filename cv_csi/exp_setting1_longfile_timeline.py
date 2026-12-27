"""Setting 1 长文件（连续时间轴）解码验证.

把每位受试者的测试文件按动作交替顺序拼成一条长序列（模拟"一段连续录制含多个动作"），
验证模板路线的长文件版解码：
    逐窗口 12 类概率 (0.10*v4 + 0.90*v9) → 时间轴平滑 (box k) → 逐帧 argmax + margin 规则
    → 逐段选模板（活跃门控 v6 pa box21 > 0.70，非活跃回到该动作 rest 模板）
输出:
  - 窗口级分类准确率、逐文件多数投票准确率、分段情况（段数/每段时长）
  - 姿态指标 (sel5 窗口, eval_combined): PCK@20 / MPJPE / 活跃角 / 全部角 / E1 / E3
在 val 长文件上选 (k, tau)，test 仅报告；并与文件级 v9 最终配置（val 0.8959 / test 0.9054）对照。
"""
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
KS = [11, 21, 41, 81]
TAUS = [0.0, 0.05, 0.10, 0.15]
K_PA, THR = 21, 0.70


def box_smooth(x, k):
    if k <= 1:
        return x
    n = len(x)
    half = k // 2
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], dtype=np.float64), np.cumsum(x, 0)], 0)
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    out = (cs[hi] - cs[lo]) / (hi - lo)[:, None] if x.ndim == 2 else (cs[hi] - cs[lo]) / (hi - lo)
    return out.astype(np.float32)


def subject_order(f, e, y, mk):
    """把同一受试者的文件按动作交替（轮转）拼成顺序，返回该受试者行的全局索引序列."""
    files = sorted(set(str(x) for x in f[mk]))
    f_act = {fh: str(y[mk][f[mk] == fh][0]) for fh in files}
    groups = {}
    for fh in files:
        groups.setdefault(f_act[fh], []).append(fh)
    keys = sorted(groups)
    order_files = []
    while any(groups[k] for k in keys):
        for k in keys:
            if groups[k]:
                order_files.append(groups[k].pop(0))
    seq = []
    for fh in order_files:
        ii = mk[f[mk] == fh]
        ii = ii[np.argsort(e[ii])]
        seq.extend(ii.tolist())
    return np.array(seq, dtype=int), order_files


def decode_timeline(D4, D9, D6, tpl, rest, k, tau, thr=THR, kpa=K_PA):
    f, e, s, y = D4['f'], D4['e'], D4['s'], D4['y']
    n = len(f)
    P = np.zeros((n, 15, 2), dtype='float32')
    lbl = np.empty(n, dtype=object)
    alpha_all = np.zeros(n, dtype='float32')
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        order, _ = subject_order(f, e, y, mk)   # 全局行号, 按时间轴排好
        loc = np.searchsorted(mk, order)        # 受试者内局部行号 (p12_sj / pa_sj 均按受试者内行号存)
        acts12 = [str(x) for x in D9['acts12_%d' % sj]]
        acts4 = sorted([str(x) for x in D4['acts11_%d' % sj]] + ['stand'])
        si = acts12.index('stand')
        p4_raw = D4['p12_%d' % sj][loc]
        assert p4_raw.shape[1] == len(acts4), (p4_raw.shape, acts4)
        # v4 的 12 类列顺序随该受试者/划分中出现的动作而变, 按类名对齐到 v9 的 acts12
        p4 = np.zeros((len(loc), len(acts12)), dtype=np.float32)
        for j, a in enumerate(acts4):
            p4[:, acts12.index(a)] = p4_raw[:, j]
        p9 = D9['p12_%d' % sj][loc]
        pm = 0.10 * box_smooth(p4, k) + 0.90 * box_smooth(p9, k)
        o = np.argsort(pm, axis=1)[:, ::-1]
        pred = o[:, 0].copy()
        margin = pm[np.arange(len(pm)), o[:, 0]] - pm[np.arange(len(pm)), o[:, 1]]
        pred[(pred == si) | (margin < tau)] = si
        pas = box_smooth(D6['pa_%d' % sj][loc], kpa)
        alpha = (pas > thr).astype('float32')
        Tpl = np.stack([tpl[(sj, 'stand')] if a == 'stand' else tpl[(sj, a)] for a in acts12])
        Rst = np.stack([rest[(sj, a)] for a in acts12])
        Po = alpha[:, None, None] * Tpl[pred] + (1 - alpha)[:, None, None] * Rst[pred]
        g = order
        P[g] = Po.astype('float32')
        lbl[g] = np.array(acts12, dtype=object)[pred]
        alpha_all[g] = alpha
    return P, lbl, alpha_all


def segments(seq_labels):
    """连续同标签段: [(label, start, length)]"""
    segs = []
    start = 0
    for i in range(1, len(seq_labels) + 1):
        if i == len(seq_labels) or seq_labels[i] != seq_labels[start]:
            segs.append((seq_labels[start], start, i - start))
            start = i
    return segs


def eval_split(split, D4, D9, D6, tpl, rest, rmap, REF):
    f, e, s, y = D4['f'], D4['e'], D4['s'], D4['y']
    y = np.array([str(v) for v in y], dtype=object)
    sel5 = (e % 5 == 4)
    files = np.array([str(v) for v in f], dtype=object)
    Y = np.stack([rmap[fh]['kps'][int(fr)] for fh, fr in zip(files, e)]).astype('float32')
    M_ = np.stack([rmap[fh]['label_mask'][int(fr)] for fh, fr in zip(files, e)])
    out = {}
    print('\n===== %s (rows %d, sel5 %d) =====' % (split, len(f), int(sel5.sum())), flush=True)
    for k in KS:
        for tau in TAUS:
            P, lbl, alpha = decode_timeline(D4, D9, D6, tpl, rest, k, tau)
            acc_all = float((lbl == y).mean())
            acc_s5 = float((lbl[sel5] == y[sel5]).mean())
            # 逐文件多数投票
            ok = 0
            errs = []
            for fh in np.unique(files):
                ii = np.flatnonzero(files == fh)
                vals, cnt = np.unique(lbl[ii].astype(str), return_counts=True)
                maj = vals[np.argmax(cnt)]
                true = str(y[ii[0]])
                if maj == true:
                    ok += 1
                else:
                    errs.append('%s:%s->%s' % (fh, true, maj))
            r = M.eval_combined(P[sel5], Y[sel5], M_[sel5], s[sel5], REF)
            out['k=%d,tau=%.2f' % (k, tau)] = dict(acc_all=acc_all, acc_sel5=acc_s5,
                                                    file_maj='%d/%d' % (ok, len(np.unique(files))),
                                                    errs=errs, **r)
            print('  k=%-2d tau=%.2f  accAll %.3f  accSel5 %.3f  file投票 %2d/%d  PCK %.4f  MPE %.4f  角A %5.2f  角All %5.2f  E1 %.3f  E3 %.3f' % (
                k, tau, acc_all, acc_s5, ok, len(np.unique(files)), r['pck'], r['mpjpe'],
                r['ang'], r['ang_all'], r['e1'], r['e3']), flush=True)
    return out


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    def load_dict(path):
        z = np.load(path)
        out = {}
        for k in z.files:
            s_, a_ = k.split(':', 1)
            out[(int(s_), a_)] = z[k].astype('float32')
        return out
    tpl = load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    res = {}
    for split in ('val', 'test'):
        D4 = np.load(osp.join(RES, 'setting1_v4_%s_probs.npz' % split), allow_pickle=True)
        D9 = np.load(osp.join(RES, 'setting1_v9_%s_probs.npz' % split), allow_pickle=True)
        D6 = np.load(osp.join(RES, 'setting1_v6_%s_probs.npz' % split), allow_pickle=True)
        out = eval_split(split, D4, D9, D6, tpl, rest, rmap, REF)
        res[split] = out

    # val 选优 (PCK), 打印 test 最佳与分段明细
    best_val = max(res['val'].items(), key=lambda kv: kv[1]['pck'])
    print('\nval 选优: %s  PCK %.4f' % (best_val[0], best_val[1]['pck']), flush=True)
    kk, tt = [x.split('=') for x in best_val[0].split(',')]
    kb = int(kk[1]); tb = float(tt[1])
    print('对应 test: %s' % json.dumps(res['test'][best_val[0]], ensure_ascii=False), flush=True)

    # test 分段明细
    D4 = np.load(osp.join(RES, 'setting1_v4_test_probs.npz'), allow_pickle=True)
    D9 = np.load(osp.join(RES, 'setting1_v9_test_probs.npz'), allow_pickle=True)
    D6 = np.load(osp.join(RES, 'setting1_v6_test_probs.npz'), allow_pickle=True)
    P, lbl, alpha = decode_timeline(D4, D9, D6, tpl, rest, kb, tb)
    f, e, s, y = D4['f'], D4['e'], D4['s'], np.array([str(v) for v in D4['y']], dtype=object)
    print('\ntest 长文件分段（val 选优 k=%d tau=%.2f）:' % (kb, tb), flush=True)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        order, ofiles = subject_order(f, e, y, mk)
        segs = segments(lbl[order])
        # 文件边界位置
        bounds = np.cumsum([int((f[mk] == fh).sum()) for fh in ofiles])[:-1]
        print('  受试者%d 文件顺序: %s' % (sj, ' -> '.join(ofiles)), flush=True)
        print('    预测段(%d): %s' % (len(segs), ', '.join('%s[%d+%d]' % x for x in segs)), flush=True)
        print('    文件边界行: %s' % (bounds.tolist(),), flush=True)

    with open(osp.join(RES, 'setting1_longfile_timeline.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\n已保存 setting1_longfile_timeline.json', flush=True)


if __name__ == '__main__':
    main()
