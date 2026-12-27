"""诊断: 无模型 CSI 运动能量能否跨场次检测"姿态变化 + 同一姿态持续时长".

思路 (对应 2026-12-25 与用户的讨论):
  跨场次偏移集中在静态幅度分量 (幅度 |z| 1.2~1.5, 差分 |z|≈0),
  因此不学绝对 CSI 长相, 只用对指纹不敏感的变化量:
    - 帧间幅度差分能量 (per-link L2 归一化后)
    - 子载波间方差 (scvar)
  与相机真值比较:
    - GT 姿态变化: 相对站立参考的姿态偏离 (canonical 坐标, 逐帧)
    - GT 运动量:   相机关键点帧间速度
  评估:
    1) 帧级 AUROC (CSI 能量 vs GT 姿态变化 / GT 运动)
    2) 阈值分段后: 变化点检测 F1 (±1s 容差), 段持续时长误差
  对照: 同场次 new_tata (108 文件) vs 跨场次今晚 7 文件 (cv_csi/test).
"""
import glob
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_test_session_reg as R         # noqa: E402

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def smooth(x, k):
    if k <= 1:
        return x
    return np.convolve(x, np.ones(k) / k, mode='same')


def thr_adaptive(sm, lo_q=10, hi_q=95, frac=0.35):
    lo = float(np.percentile(sm, lo_q))
    hi = float(np.percentile(sm, hi_q))
    return lo + frac * (hi - lo)


def segs_from_mask(mask, ts, min_len=0.3, merge_gap=1.0):
    """True 段 -> [(t0,t1)] (秒, 相对 ts[0])."""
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


def roc_auc(score, label):
    score = np.asarray(score, np.float64)
    label = np.asarray(label, bool)
    n1 = int(label.sum()); n0 = int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(score)
    ranks = np.empty(len(score), np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # 平均秩处理并列
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = np.mean(ranks[order[i:j + 1]])
        i = j + 1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def match_points(pred, gt, tol=1.0):
    """1D 变化点匹配: 每个 gt 点配最近 pred (|Δ|<=tol), 一对一."""
    used = [False] * len(pred)
    tp = 0
    errs = []
    for g in gt:
        best, bi = None, -1
        for i, p in enumerate(pred):
            if used[i]:
                continue
            d = abs(p - g)
            if d <= tol and (best is None or d < best):
                best, bi = d, i
        if bi >= 0:
            used[bi] = True
            tp += 1
            errs.append(best)
    fp = len(pred) - tp
    fn = len(gt) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(tp=tp, fp=fp, fn=fn, prec=float(prec), rec=float(rec), f1=float(f1),
                mae=float(np.mean(errs)) if errs else float('nan'))


def analyze_file(name, csi, ts, kps, vis, ref, is_new=False, smooth_sec=0.5):
    """单文件: 计算 GT 与 CSI 能量 + 帧级 AUC + 变化点/时长误差."""
    n = len(ts)
    fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
    k = max(3, int(round(smooth_sec * fps)) | 1)

    # ---- GT 姿态偏离 (相对站立参考) ----
    d = np.linalg.norm(kps - ref[None], axis=-1)            # (n,15)
    m = vis >= 0.5
    dev = np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)
    dev_s = smooth(dev, k)

    # ---- GT 运动量 (关键点帧间速度) ----
    step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=-1)
    m2 = (vis >= .5)
    spd = np.where(m2, step, 0).sum(1) / np.maximum(m2.sum(1), 1)
    spd_s = smooth(spd, k)

    # ---- CSI 能量 ----
    diff = T.make_feature(csi, 'diff', 'perlink')           # (n,192)
    e_diff = (diff ** 2).mean(axis=1)
    e_diff_s = smooth(e_diff, k)
    scvar = T.make_feature(csi, 'scvar', 'perlink')         # (n,4)
    e_sc = (scvar ** 2).mean(axis=1)
    e_sc_s = smooth(e_sc, k)

    # ---- GT / 预测标签 (各自文件内自适应阈值) ----
    lab_dev = dev_s > thr_adaptive(dev_s)
    lab_spd = spd_s > thr_adaptive(spd_s)
    pred_diff = e_diff_s > thr_adaptive(e_diff_s)
    pred_sc = e_sc_s > thr_adaptive(e_sc_s)

    t = ts - ts[0]
    out = dict(
        file=name, n=n, dur=float(t[-1]),
        gt_core_frac=float(lab_dev.mean()),
        gt_move_frac=float(lab_spd.mean()),
        auc_dev_diff=roc_auc(e_diff_s, lab_dev),
        auc_spd_diff=roc_auc(e_diff_s, lab_spd),
        auc_dev_sc=roc_auc(e_sc_s, lab_dev),
        auc_spd_sc=roc_auc(e_sc_s, lab_spd),
        dev_med_stand=float(np.percentile(dev_s, 10)),
        dev_p95=float(np.percentile(dev_s, 95)),
    )
    # 变化点: GT 段边界 (dev 与 speed 分别), pred 段边界
    for tag, lab, pred in (('dev', lab_dev, pred_diff), ('spd', lab_spd, pred_diff)):
        gsegs = segs_from_mask(lab, ts)
        psegs = segs_from_mask(pred, ts)
        gb = [a for a, _ in gsegs] + [b for _, b in gsegs]
        pb = [a for a, _ in psegs] + [b for _, b in psegs]
        mp = match_points(pb, gb, tol=1.0)
        # 段持续时长误差 (匹配到最近 GT 段的 |dur diff|)
        derr = []
        for a, b in psegs:
            if not gsegs:
                break
            j = int(np.argmin([abs(a - ga) for ga, _ in gsegs]))
            derr.append(abs((b - a) - (gsegs[j][1] - gsegs[j][0])))
        out[f'cp_{tag}'] = dict(n_gt=len(gb), n_pred=len(pb), **mp,
                                dur_mae=float(np.mean(derr)) if derr else float('nan'),
                                n_gt_seg=len(gsegs), n_pred_seg=len(psegs))
    return out


def main():
    print('加载 new_tata ...', flush=True)
    new_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(new_recs)
    print('new_tata 文件数=%d  subjects=%s' % (
        len(new_recs), sorted(set(r['subject'] for r in new_recs))), flush=True)

    # 跨场次: 今晚 7 个文件
    test_recs = R.load_new_records()
    print('今晚文件数=%d' % len(test_recs), flush=True)

    rows_new, rows_test = [], []
    for r in test_recs:
        ref = REF[r['subject']]
        d = analyze_file(r['file'], r['csi'], r['ts'], r['kps'], r['vis'], ref, is_new=True)
        rows_test.append(d)
    for r in new_recs:
        ref = REF[r['subject']]
        d = analyze_file(r['file'], r['csi'], r['ts'], r['kps'], r['vis'], ref)
        rows_new.append(d)

    def summarize(rows, tag):
        print('\n===== %s (%d 文件) =====' % (tag, len(rows)), flush=True)
        for key in ('auc_dev_diff', 'auc_spd_diff', 'auc_dev_sc', 'auc_spd_sc'):
            vals = [x[key] for x in rows if np.isfinite(x[key])]
            print('  %-16s mean %.3f  median %.3f  min %.3f  max %.3f' % (
                key, np.mean(vals), np.median(vals), np.min(vals), np.max(vals)), flush=True)
        for key in ('cp_dev', 'cp_spd'):
            for m in ('prec', 'rec', 'f1', 'mae', 'dur_mae'):
                vals = [x[key][m] for x in rows if np.isfinite(x[key][m])]
                print('  %-12s %-8s mean %.3f' % (key, m, np.mean(vals)), flush=True)
    summarize(rows_new, 'new_tata 同场次')
    summarize(rows_test, '今晚 7 文件 跨场次')

    print('\n今晚逐文件:', flush=True)
    for x in rows_test:
        print('  %-8s dur=%5.1fs core=%.2f move=%.2f | AUC_dev %.3f AUC_spd %.3f | cp_dev F1 %.3f mae %.2f durMAE %.2f | cp_spd F1 %.3f' % (
            x['file'], x['dur'], x['gt_core_frac'], x['gt_move_frac'],
            x['auc_dev_diff'], x['auc_spd_diff'], x['cp_dev']['f1'], x['cp_dev']['mae'], x['cp_dev']['dur_mae'],
            x['cp_spd']['f1']), flush=True)

    out = dict(new_summary=None, test_summary=None, test_rows=rows_test)
    with open(osp.join(RES, 'posture_change_energy.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(test_rows=rows_test, new_rows=rows_new), fh, ensure_ascii=False, indent=1, default=float)
    print('\n已保存 posture_change_energy.json', flush=True)


if __name__ == '__main__':
    main()
