"""姿态变化实时检测: 因果滑窗 CSI 运动能量 + 因果自适应阈值 + 状态机.

输出: 变化时刻 + 每段持续时长 (动/静), 并画图对比相机真值.
- 因果性: 能量只用过去 1s 窗; 阈值只用过去 BASE_WIN 秒的窗内分位数;
          状态机 enter/exit 确认; 无整文件统计量.
- 参数在 new_tata 上选一次, 今晚 7 文件 (跨场次) 直接套用.
- 对照: 上轮非因果能量阈值 (今晚: AUROC 0.704 / 变化点F1 0.343 / 段F1 0.507 / 时长MAE 4.3s / IoU 0.302).
"""
import json
import os
import os.path as osp
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_test_session_reg as R         # noqa: E402
import diag_posture_change_energy as D   # noqa: E402
import diag_posture_change_sweep as SW   # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

RES = r'D:\WiFi-CSI\results'
FIGDIR = osp.join(RES, 'figs_posture_change')
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
TATA = r'D:\WiFi-CSI\cv_csi\tata'
GT_DEV_THR = 0.03
SMTH_SEC = 1.0


def smooth_centered(x, k):
    return np.convolve(x, np.ones(k) / k, mode='same')


def causal_ma(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - k + 1)
    return (cs[idx + 1] - cs[lo]) / (idx + 1 - lo)


def causal_thr(e_s, fps, base_sec=40.0, frac=0.35, warm_sec=2.0, stride=5):
    Tn = len(e_s)
    base = max(int(round(base_sec * fps)), 20)
    warm = int(round(warm_sec * fps))
    idx = np.arange(0, Tn, stride)
    thr_at = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        if i + 1 < warm:
            continue
        w = e_s[max(0, i + 1 - base):i + 1]
        q10, q95 = np.percentile(w, [10, 95])
        thr_at[j] = q10 + frac * (q95 - q10)
    out = np.full(Tn, np.nan)
    j_of = np.searchsorted(idx, np.arange(Tn), side='right') - 1
    v = j_of >= 0
    out[v] = thr_at[j_of[v]]
    if np.isfinite(out).any():
        first = int(np.argmax(np.isfinite(out)))
        for t in range(first + 1, Tn):
            if not np.isfinite(out[t]):
                out[t] = out[t - 1]
    return out


def state_machine(e_s, thr, fps, enter_sec=0.25, exit_sec=0.5):
    ent = max(1, int(round(enter_sec * fps)))
    ext = max(1, int(round(exit_sec * fps)))
    pred = np.zeros(len(e_s), bool)
    active = False
    ec = xc = 0
    for t in range(len(e_s)):
        above = bool(np.isfinite(thr[t]) and e_s[t] > thr[t])
        if not active:
            ec = ec + 1 if above else 0
            if ec >= ent:
                active = True
                xc = 0
        else:
            if above:
                xc = 0
            else:
                xc += 1
            if xc >= ext:
                active = False
                ec = 0
        pred[t] = active
    return pred


def prep(recs, REF):
    items = []
    for r in recs:
        ts = r['ts']; csi = r['csi']; kps = r['kps']; vis = r['vis']
        n = len(ts)
        fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
        k = max(3, int(round(SMTH_SEC * fps)) | 1)
        ref = REF[r['subject']]
        d = np.linalg.norm(kps - ref[None], axis=-1)
        m = vis >= 0.5
        dev = np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)
        step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=-1)
        spd = np.where(m, step, 0).sum(1) / np.maximum(m.sum(1), 1)
        dev_s = smooth_centered(dev, k)
        spd_s = smooth_centered(spd, k)
        diff = T.make_feature(csi, 'diff', 'perlink')
        e = (diff ** 2).mean(axis=1)
        items.append(dict(file=r['file'], ts=ts, fps=fps, dev_s=dev_s, spd_s=spd_s,
                          e=e, k=k, n=n))
    return items


def detect_file(it, base_sec, frac, enter_sec=0.25, exit_sec=0.5, warm_sec=2.0):
    fps = it['fps']
    ks = max(3, int(round(SMTH_SEC * fps)) | 1)
    e_s = causal_ma(it['e'], ks)
    thr = causal_thr(e_s, fps, base_sec=base_sec, frac=frac, warm_sec=warm_sec)
    pred = state_machine(e_s, thr, fps, enter_sec=enter_sec, exit_sec=exit_sec)
    return e_s, thr, pred


def eval_item(it, e_s, pred, ts_shift=True):
    ts = it['ts']
    gmask = it['dev_s'] > GT_DEV_THR
    t0 = ts[0]
    gsegs = SW.segs(gmask, ts, 0.5, 1.0)
    psegs = SW.segs(pred, ts, 0.5, 1.0)
    mt = SW.eval_pair(psegs, gsegs, pred, gmask, tol=1.0)
    mt['file'] = it['file']
    mt['auroc'] = D.roc_auc(e_s, gmask)
    mt['n_gt_seg'] = len(gsegs); mt['n_pred_seg'] = len(psegs)
    mt['gsegs'] = gsegs; mt['psegs'] = psegs
    mt['gmask'] = gmask
    return mt


def summarize(rows, tag):
    print('\n===== %s (%d 文件) =====' % (tag, len(rows)), flush=True)
    for key in ('auroc', 'cp_f1', 'cp_mae', 'seg_f1', 'seg_prec', 'seg_rec', 'dur_mae', 'frame_iou'):
        v = [x[key] for x in rows if np.isfinite(x[key])]
        if v:
            print('  %-10s mean %.3f  median %.3f' % (key, float(np.mean(v)), float(np.median(v))), flush=True)
    print('  GT 段数 %.1f / 预测段数 %.1f' % (
        np.mean([x['n_gt_seg'] for x in rows]), np.mean([x['n_pred_seg'] for x in rows])), flush=True)


def plot_file(it, e_s, thr, mt, out_path):
    ts = it['ts'] - it['ts'][0]
    dev_s = it['dev_s']
    gmask = mt['gmask']; pred = pred_from_segs(mt['psegs'], len(ts))
    t0 = ts[0]
    dur = ts[-1] - ts[0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.3, 1.0]))
    # ax1: 能量 + 阈值 + 区间
    ax1.plot(ts, e_s, color='#1f77b4', lw=0.9, label='CSI 运动能量 (因果滑窗 1s)')
    ax1.plot(ts, thr, color='#7f7f7f', ls='--', lw=1.1, label='实时自适应阈值 (因果)')
    ymax = float(np.nanmax(np.concatenate([e_s, thr[np.isfinite(thr)]]))) * 1.08
    for a, b in mt['gsegs']:
        ax1.axvspan(a, b, color='#2ca02c', alpha=0.16)
    for a, b in mt['psegs']:
        ax1.axvspan(a, b, color='#ff7f0e', alpha=0.10)
    # 预测变化点
    for a, b in mt['psegs']:
        ax1.axvline(a, color='#d62728', ls=':', lw=1.0)
        ax1.axvline(b, color='#d62728', ls=':', lw=1.0)
        ax1.annotate('%.1fs' % (b - a), xy=(0.5 * (a + b), ymax * 0.93),
                     ha='center', va='top', fontsize=8, color='#b34700')
    ax1.set_ylim(0, ymax)
    ax1.set_ylabel('能量 / 阈值')
    ax1.set_title('%s  |  AUROC %.2f · 变化点F1 %.2f (±1s) · 段F1 %.2f · 段时长MAE %.1fs · 帧IoU %.2f' % (
        it['file'], mt['auroc'], mt['cp_f1'], mt['seg_f1'], mt['dur_mae'], mt['frame_iou']), fontsize=11)
    handles = [plt.Line2D([], [], color='#1f77b4', lw=1.2),
               plt.Line2D([], [], color='#7f7f7f', ls='--', lw=1.2),
               Patch(facecolor='#2ca02c', alpha=0.3),
               Patch(facecolor='#ff7f0e', alpha=0.3),
               plt.Line2D([], [], color='#d62728', ls=':', lw=1.2)]
    ax1.legend(handles, ['CSI 运动能量 (因果 1s)', '实时自适应阈值 (因果)', '真值: 姿态偏离站立 (dev>0.03)',
                         '实时检测: 姿态处于变化/非站姿段', '检测到的变化时刻 (±1s容差)'],
               loc='upper right', fontsize=8, framealpha=0.9, ncol=2)

    # ax2: 相机真值偏离 + 分段条
    ax2.plot(ts, dev_s, color='#2ca02c', lw=1.0, label='相机真值: 相对站立姿态偏离')
    ax2.axhline(GT_DEV_THR, color='#2ca02c', ls='--', lw=0.9, alpha=0.7)
    # 真值/预测 区间条 (底/顶)
    for a, b in mt['gsegs']:
        ax2.add_patch(plt.Rectangle((a, -0.0035), b - a, 0.0016, color='#2ca02c', alpha=0.8))
    for a, b in mt['psegs']:
        ax2.add_patch(plt.Rectangle((a, -0.0015), b - a, 0.0016, color='#ff7f0e', alpha=0.9))
    ax2.set_ylim(-0.005, float(np.nanmax(dev_s)) * 1.05)
    ax2.set_xlim(0, dur)
    ax2.set_xlabel('时间 (秒)')
    ax2.set_ylabel('偏离 (canonical)')
    ax2.text(0.005, 0.95, '上条: 真值姿态变化段(绿)  下条: 实时检测段(橙)', transform=ax2.transAxes,
             fontsize=8, va='top')
    ax2.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def pred_from_segs(segs, n):
    m = np.zeros(n, bool)
    # 近似: 用时间->帧索引 (0.05s)
    for a, b in segs:
        m[int(round(a * 20)):int(round(b * 20))] = True
    return m[:n]


def plot_summary(rows_test, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    keys = [('auroc', '帧级 AUROC (vs 真值dev>0.03)', 0.704),
            ('cp_f1', '变化点 F1 (±1s)', 0.343),
            ('seg_f1', '段级 F1', 0.507)]
    names = [x['file'] for x in rows_test]
    x = np.arange(len(names))
    for ax, (key, title, ref) in zip(axes, keys):
        vals = [x[key] for x in rows_test]
        ax.bar(x, vals, color='#4c72b0', alpha=0.85, label='实时能量阈值')
        ax.axhline(ref, color='#c44e52', ls='--', lw=1.2, label='上轮非因果能量阈值')
        ax.axhline(float(np.nanmean(vals)), color='#2ca02c', ls=':', lw=1.2,
                   label='7 文件均值 %.3f' % float(np.nanmean(vals)))
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, fontsize=8)
        ax.set_ylim(0, 1); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc='lower right')
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('姿态变化实时能量阈值 vs 上轮非因果基线 (今晚 7 文件, 跨场次)', fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    print('加载数据 ...', flush=True)
    new_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(new_recs)
    test_recs = R.load_new_records()
    I_new = prep(new_recs, REF)
    I_test = prep(test_recs, REF)

    # 参数扫描 (new_tata 上选)
    grid = []
    for base_sec in (20.0, 40.0, 80.0):
        for frac in (0.25, 0.35, 0.45):
            rows = []
            for it in I_new:
                e_s, thr, pred = detect_file(it, base_sec, frac)
                mt = eval_item(it, e_s, pred)
                rows.append(mt)
            cp = float(np.nanmean([x['cp_f1'] for x in rows]))
            sg = float(np.nanmean([x['seg_f1'] for x in rows]))
            iou = float(np.nanmean([x['frame_iou'] for x in rows]))
            dm = float(np.nanmean([x['dur_mae'] for x in rows]))
            grid.append(dict(base_sec=base_sec, frac=frac, cp_f1=cp, seg_f1=sg, frame_iou=iou, dur_mae=dm))
    grid.sort(key=lambda g: -g['cp_f1'])
    print('\nnew_tata 因果参数扫描 top5:', flush=True)
    for g in grid[:5]:
        print('  base=%.0fs frac=%.2f | cpF1 %.3f segF1 %.3f IoU %.3f durMAE %.2fs' % (
            g['base_sec'], g['frac'], g['cp_f1'], g['seg_f1'], g['frame_iou'], g['dur_mae']), flush=True)
    best = grid[0]
    print('选中: base=%.0fs frac=%.2f' % (best['base_sec'], best['frac']), flush=True)

    rows_new, rows_test = [], []
    for it in I_new:
        e_s, thr, pred = detect_file(it, best['base_sec'], best['frac'])
        rows_new.append(eval_item(it, e_s, pred))
    for it in I_test:
        e_s, thr, pred = detect_file(it, best['base_sec'], best['frac'])
        mt = eval_item(it, e_s, pred)
        e_s2, thr2, pred2 = e_s, thr, pred
        mt['_e_s'] = e_s2; mt['_thr'] = thr2
        rows_test.append(mt)
    summarize(rows_new, 'new_tata (同场次, 108 文件)')
    summarize(rows_test, '今晚 7 文件 (跨场次)')

    print('\n今晚逐文件 (实时能量阈值):', flush=True)
    for x in rows_test:
        print('  %-8s AUROC %.3f | 变化点F1 %.2f mae %.2fs | 段F1 %.2f | 时长MAE %.1fs | IoU %.2f | GT段 %d / 预测段 %d' % (
            x['file'], x['auroc'], x['cp_f1'], x['cp_mae'], x['seg_f1'], x['dur_mae'],
            x['frame_iou'], x['n_gt_seg'], x['n_pred_seg']), flush=True)

    # 图
    for it, mt in zip(I_test, rows_test):
        plot_file(it, mt['_e_s'], mt['_thr'], mt,
                  osp.join(FIGDIR, 'realtime_%s.png' % it['file']))
    plot_summary(rows_test, osp.join(FIGDIR, 'realtime_summary_metrics.png'))
    print('\n图已保存:', FIGDIR, flush=True)

    out = dict(best=best, grid=grid,
               new_summary={k: float(np.nanmean([x[k] for x in rows_new])) for k in
                            ('auroc', 'cp_f1', 'cp_mae', 'seg_f1', 'dur_mae', 'frame_iou')},
               test_summary={k: float(np.nanmean([x[k] for x in rows_test])) for k in
                             ('auroc', 'cp_f1', 'cp_mae', 'seg_f1', 'dur_mae', 'frame_iou')},
               test_rows=[{k: v for k, v in x.items() if not k.startswith('_') and k not in ('gmask', 'gsegs', 'psegs')}
                          for x in rows_test])
    with open(osp.join(RES, 'realtime_posture_change_energy.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print('已保存 realtime_posture_change_energy.json', flush=True)


if __name__ == '__main__':
    main()
