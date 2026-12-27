"""E3: 个体化输入归一化 —— 用目标受试者自己的 stand 段 re-fit z-score (不改权重)。

动机:
    模型的 csi_mean/csi_std 是训练集(新受试者1) 全局 fit 的; 跨人/跨批次会有尺度漂移
    (旧模型→新数据 PCK 0.7419→0.4274, 重 fit z-score 后回到 0.7686)。
    部署时先让受试者站定 3~5 秒, 用其 stand 段 CSI 的 mean/std 替换 prep 的
    csi_mean/csi_std (含 prep_diff), 权重和其它参数全部不动 —— 无标签、部署合法。

对照:
    原 prep (新受试者1 的 z-score)  vs  stand-refit prep (目标受试者自己的)
    受试者 1 (训练集) / 受试者 2 (val, 未见) / 受试者 3 (test, 未见)
"""
import argparse
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402
from make_video_ax210 import load_model  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
CK = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'


def refit_prep(prep, recs, mode='stand'):
    """用 recs 的 stand (或全部) 文件重新 fit csi_mean/csi_std (及 prep_diff)."""
    if mode == 'stand':
        fits = [r for r in recs if r['action'] == 'stand']
    else:
        fits = recs
    if not fits:
        return None
    pr = T.fit_preprocessing(fits, feat=prep['feat'], norm=prep['norm'])
    p2 = dict(prep)
    p2['csi_mean'] = pr['csi_mean']
    p2['csi_std'] = pr['csi_std']
    p2['prep_diff'] = pr['prep_diff']
    return p2


def evaluate(model, prep, info, recs):
    ref = T.standing_ref_poses(recs)
    ds = T.SeqDataset(recs, prep, dual=info['dual'])
    ds.attach(prep)
    pred, y, mask = T.predict(model, ds, dual=info['dual'])
    act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])

    m = T.metric_summary(pred, y, mask)
    pa, pok = T.joint_angles(pred, mask)
    ta, tok = T.joint_angles(y, mask)
    ae, _ = T.angle_error(pa, pok, ta, tok)
    exc = T.excursion_metrics(pred, y, mask, ref, subj, action_labels=act)
    cal = T.self_calib_ref(pred, subj, act)
    excc = T.excursion_metrics(pred, y, mask, ref, subj, action_labels=act,
                                calib_ref=cal)
    return dict(n=m['n_windows'], pck=m['pck20'], mpjpe=m['mpjpe'], ang=ae,
                e1=exc.get('amp_ratio'), e2=exc.get('dir_cos'),
                e3=exc.get('pck20_active'),
                e1c=excc.get('amp_ratio'), e2c=excc.get('dir_cos'),
                e3c=excc.get('pck20_active'), e4c=excc.get('auroc'),
                pred=pred, y=y, mask=mask, act=act, subj=subj,
                ref=ref, cal=cal, samples=ds.samples, records=ds.records)


def per_action_calib(r, thr=.2 * .218):
    """逐动作的自校准 E1/E2/E3 (固定用整段受试者的 cal 当原点)."""
    ref = np.stack([r['ref'][int(s)] for s in r['subj']])
    cal = np.stack([r['cal'][int(s)] for s in r['subj']])
    dP = r['pred'] - cal
    dT = r['y'] - ref
    out = {}
    for a in sorted(set(r['act'].tolist())):
        i = r['act'] == a
        mk = r['mask'][i]
        at = np.linalg.norm(dT[i], axis=-1)
        ap = np.linalg.norm(dP[i], axis=-1)
        active = (at > thr) & mk & (np.linalg.norm(dP[i], axis=-1) >= 0)
        m2 = T.metric_summary(r['pred'][i], r['y'][i], r['mask'][i])
        if active.sum():
            e1 = float(ap[active].mean() / max(at[active].mean(), 1e-12))
            num = (dP[i] * dT[i]).sum(-1)
            den = ap * at
            cos = np.where(den > 1e-9, num / np.maximum(den, 1e-12), np.nan)
            c = cos[active]
            c = c[np.isfinite(c)]
            e2 = float(np.median(c)) if c.size else float('nan')
            e3 = float((np.linalg.norm(r['pred'][i] - r['y'][i], axis=-1)[active]
                        <= thr).mean())
        else:
            e1 = e2 = e3 = float('nan')
        out[a] = dict(pck=m2['pck20'], mpjpe=m2['mpjpe'], e1=e1, e2=e2, e3=e3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', choices=['stand', 'all'], default='stand',
                    help='stand=只用 stand 文件(部署合法); all=用该受试者全部文件统计(诊断上界, 仍不用标签)')
    args = ap.parse_args()

    recs_new = T.load_records(NEW)
    model, prep, info, ck = load_model(CK)
    print('模型 %s  arch=%s dual=%s best_ep=%s'
          % (CK.rsplit('\\', 1)[-1], info['arch'], info['dual'], ck.get('best_epoch')))
    print('原 prep: feat=%s norm=%s | refit 口径: %s' % (prep['feat'], prep['norm'], args.refit))

    groups = [
        ('受试者1 (训练集, seen)', [r for r in recs_new if r['subject'] == 1]),
        ('受试者2 (val, 未见)', [r for r in recs_new if r['subject'] == 2]),
        ('受试者3 (test, 未见)', [r for r in recs_new if r['subject'] == 3]),
    ]
    results = {}
    for tag, recs in groups:
        ra = evaluate(model, prep, info, recs)
        p2 = refit_prep(prep, recs, mode=args.refit)
        rb = evaluate(model, p2, info, recs) if p2 is not None else None
        results[tag] = (ra, rb)
        print('\n' + '=' * 112)
        print('%s   (窗口 %d)' % (tag, ra['n']))
        print('=' * 112)
        print('  %-30s %12s %12s %12s'
              % ('指标', '原 prep', 'stand-refit', '变化'))
        for key, name in [('pck', 'PCK@20'), ('mpjpe', 'MPJPE'),
                          ('ang', '全部角误差°'), ('e1c', '自校 E1'),
                          ('e2c', '自校 E2'), ('e3c', '自校 E3'),
                          ('e4c', '自校 E4 AUROC')]:
            a = ra[key]
            b = rb[key] if rb else float('nan')
            print('  %-30s %12.4f %12.4f %+12.4f' % (name, a, b, b - a))
        if rb:
            ratio = (np.asarray(p2['csi_std'], float) /
                     np.maximum(np.asarray(prep['csi_std'], float), 1e-9))
            print('  z-score std 比值 (stand-refit / 原): 中位 %.3f  [p10 %.3f, p90 %.3f]'
                  % (float(np.median(ratio)), float(np.percentile(ratio, 10)),
                     float(np.percentile(ratio, 90))))

    # 受试者3 逐动作
    tag = groups[2][0]
    ra, rb = results[tag]
    pa = per_action_calib(ra)
    pb = per_action_calib(rb) if rb else None
    print('\n' + '=' * 112)
    print('受试者3 逐动作: PCK@20 / 自校 E1 (原 prep -> stand-refit)')
    print('=' * 112)
    print('  %-22s %18s %18s %14s %14s'
          % ('动作', 'PCK 原->refit', '自校E1 原->refit', 'E2', 'E3'))
    for a in sorted(pa):
        x, y = pa[a], (pb[a] if pb else {})
        print('  %-22s %8.4f -> %-8.4f %8.3f -> %-8.3f %5.3f -> %-5.3f %5.3f'
              % (T.ACTION_CN.get(a, a), x['pck'], y.get('pck', float('nan')),
                 x['e1'], y.get('e1', float('nan')),
                 x['e2'], y.get('e2', float('nan')), x['e3']))


if __name__ == '__main__':
    main()
