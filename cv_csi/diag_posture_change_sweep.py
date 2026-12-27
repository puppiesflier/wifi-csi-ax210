"""扫描: 姿态变化检测 (CSI 运动能量) 的平滑/阈值/最小段长参数.

GT 定义: 相机真值相对站立参考的姿态偏离 dev_s, 固定阈值 (canonical 单位, 0.03)
         或 per-file 自适应阈值 (可选) 分段 -> 真值变化点 + 每段持续时长.
CSI 信号: 帧间幅度差分能量 e_diff (per-link L2 归一化), 平滑 k 秒,
          阈值 = p10 + frac*(p95-p10), 分段 + 最小段长/合并间隙.
指标: 变化点 F1 (±1s), 段级 precision/recall, 段时长 MAE, 逐文件 IoU.
调参: 在 new_tata (同场次 108 文件) 上选 (k, frac, min_len, merge_gap),
      再原样应用到今晚 7 文件 (跨场次), 不针对今晚调参.
"""
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_test_session_reg as R         # noqa: E402
import diag_posture_change_energy as D   # noqa: E402

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
GT_DEV_THR = 0.03          # canonical 坐标下相对站立参考的偏离阈值


def smooth(x, k):
    if k <= 1:
        return x
    return np.convolve(x, np.ones(k) / k, mode='same')


def segs(mask, ts, min_len, merge_gap):
    t = ts - ts[0]
    regs, st = [], None
    for i, a in enumerate(mask):
        if a and st is None:
            st = i
        elif not a and st is not None:
            if t[i] - t[st] >= min_len:
                regs.append((float(t[st]), float(t[i])))
            st = None
    if st is not None and t[-1] - t[st] >= min_len:
        regs.append((float(t[st]), float(t[-1])))
    merged = []
    for a, b in regs:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def eval_pair(psegs, gsegs, pmask, gmask, tol=1.0):
    gb = [a for a, _ in gsegs] + [b for _, b in gsegs]
    pb = [a for a, _ in psegs] + [b for _, b in psegs]
    mt = D.match_points(pb, gb, tol=tol)
    # 段级: 预测段与 GT 段是否时间重叠 (IoU>0.1) -> 匹配; 简化: 按最近中心匹配
    pc = [(a + b) / 2 for a, b in psegs]
    gc = [(a + b) / 2 for a, b in gsegs]
    used = [False] * len(gc)
    seg_tp = 0
    derr, iou_all = [], []
    for (a, b), c in zip(psegs, pc):
        best, bi = None, -1
        for i, (ga, gb2) in enumerate(gsegs):
            if used[i]:
                continue
            # 段级重叠 IoU
            inter = max(0.0, min(b, gb2) - max(a, ga))
            union = max(b, gb2) - min(a, ga)
            iou = inter / union if union > 0 else 0.0
            d = abs(c - (ga + gb2) / 2)
            if iou > 0.1:
                if best is None or d < best:
                    best, bi = d, i
        if bi >= 0:
            used[bi] = True
            seg_tp += 1
            ga, gb2 = gsegs[bi]
            derr.append(abs((b - a) - (gb2 - ga)))
    seg_prec = seg_tp / max(len(psegs), 1)
    seg_rec = seg_tp / max(len(gsegs), 1)
    seg_f1 = 2 * seg_prec * seg_rec / max(seg_prec + seg_rec, 1e-9)
    # 逐帧 IoU (GT active vs pred active)
    inter = (pmask & gmask).sum(); union = (pmask | gmask).sum()
    iou = inter / union if union else float('nan')
    return dict(cp_f1=mt['f1'], cp_mae=mt['mae'], cp_prec=mt['prec'], cp_rec=mt['rec'],
                seg_f1=seg_f1, seg_prec=seg_prec, seg_rec=seg_rec,
                dur_mae=float(np.mean(derr)) if derr else float('nan'),
                frame_iou=float(iou), n_gt_seg=len(gsegs), n_pred_seg=len(psegs))


def main():
    print('加载 new_tata ...', flush=True)
    new_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(new_recs)
    test_recs = R.load_new_records()

    def prep(recs, name_tag):
        items = []
        for r in recs:
            ts = r['ts']; kps = r['kps']; vis = r['vis']; csi = r['csi']
            n = len(ts)
            fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
            ref = REF[r['subject']]
            d = np.linalg.norm(kps - ref[None], axis=-1)
            m = vis >= 0.5
            dev = np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)
            diff = T.make_feature(csi, 'diff', 'perlink')
            e = (diff ** 2).mean(axis=1)
            items.append(dict(file=r['file'], ts=ts, dev=dev, e=e, fps=fps,
                              dur=float(ts[-1] - ts[0])))
        return items

    new_items = prep(new_recs, 'new')
    test_items = prep(test_recs, 'test')

    # 检查 GT dev 分布
    devs = np.concatenate([x['dev'] for x in new_items])
    print('new_tata dev 分位 p10/50/90/99: %.4f %.4f %.4f %.4f' % tuple(
        np.percentile(devs, [10, 50, 90, 99])), flush=True)

    def run(items, k_sec, frac, min_len, merge_gap):
        out = []
        for it in items:
            k = max(3, int(round(k_sec * it['fps'])) | 1)
            dev_s = smooth(it['dev'], k)
            e_s = smooth(it['e'], k)
            gmask = dev_s > GT_DEV_THR
            thr = np.percentile(e_s, 10) + frac * (np.percentile(e_s, 95) - np.percentile(e_s, 10))
            pmask = e_s > thr
            gsegs = segs(gmask, it['ts'], min_len, merge_gap)
            psegs = segs(pmask, it['ts'], min_len, merge_gap)
            m = eval_pair(psegs, gsegs, pmask, gmask)
            m['file'] = it['file']; m['n_gt_seg'] = len(gsegs); m['n_pred_seg'] = len(psegs)
            out.append(m)
        return out

    # 参数扫描 (在 new_tata 上选)
    grid = []
    for k_sec in (0.5, 1.0, 1.5, 2.0):
        for frac in (0.15, 0.25, 0.35, 0.45):
            for min_len in (0.5, 1.0):
                for merge_gap in (1.0, 2.0):
                    rows = run(new_items, k_sec, frac, min_len, merge_gap)
                    f1 = float(np.nanmean([x['cp_f1'] for x in rows]))
                    sf1 = float(np.nanmean([x['seg_f1'] for x in rows]))
                    iou = float(np.nanmean([x['frame_iou'] for x in rows]))
                    dmae = float(np.nanmean([x['dur_mae'] for x in rows]))
                    grid.append(dict(k=k_sec, frac=frac, min_len=min_len, merge_gap=merge_gap,
                                     cp_f1=f1, seg_f1=sf1, frame_iou=iou, dur_mae=dmae))
    grid.sort(key=lambda d: -d['cp_f1'])
    print('\nnew_tata 参数扫描 top10 (按变化点 F1):', flush=True)
    for g in grid[:10]:
        print('  k=%.1f frac=%.2f min=%.1f gap=%.1f | cpF1 %.3f segF1 %.3f IoU %.3f durMAE %.2fs' % (
            g['k'], g['frac'], g['min_len'], g['merge_gap'], g['cp_f1'], g['seg_f1'], g['frame_iou'], g['dur_mae']), flush=True)
    best = grid[0]
    print('\n选中参数 (来自 new_tata): k=%.1f frac=%.2f min=%.1f gap=%.1f' % (
        best['k'], best['frac'], best['min_len'], best['merge_gap']), flush=True)

    rows_new = run(new_items, best['k'], best['frac'], best['min_len'], best['merge_gap'])
    rows_test = run(test_items, best['k'], best['frac'], best['min_len'], best['merge_gap'])

    def summ(rows, tag):
        print('\n===== %s (%d 文件) =====' % (tag, len(rows)), flush=True)
        for key in ('cp_f1', 'cp_mae', 'seg_f1', 'seg_prec', 'seg_rec', 'dur_mae', 'frame_iou'):
            v = [x[key] for x in rows if np.isfinite(x[key])]
            print('  %-10s mean %.3f  median %.3f' % (key, np.mean(v), np.median(v)), flush=True)
        print('  GT 段数 mean %.1f / 预测段数 mean %.1f' % (
            np.mean([x['n_gt_seg'] for x in rows]), np.mean([x['n_pred_seg'] for x in rows])), flush=True)
    summ(rows_new, 'new_tata 同场次')
    summ(rows_test, '今晚 7 文件 跨场次')

    print('\n今晚逐文件:', flush=True)
    for x in rows_test:
        print('  %-8s GT段 %2d / 预测段 %2d | 变化点 F1 %.2f mae %.2fs | 段 F1 %.2f | 时长 MAE %.2fs | 帧 IoU %.2f' % (
            x['file'], x['n_gt_seg'], x['n_pred_seg'], x['cp_f1'], x['cp_mae'],
            x['seg_f1'], x['dur_mae'], x['frame_iou']), flush=True)

    with open(osp.join(RES, 'posture_change_sweep.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(best=best, grid=grid, new_rows=rows_new, test_rows=rows_test), fh,
                  ensure_ascii=False, indent=1, default=float)
    print('\n已保存 posture_change_sweep.json', flush=True)


if __name__ == '__main__':
    main()
