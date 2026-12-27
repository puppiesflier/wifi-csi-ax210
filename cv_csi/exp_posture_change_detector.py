"""在 diff 特征上训练小变化检测器: "此刻姿态是否已偏离站立"(dev>0.03) / "是否在动".

流程
-----
  训练:  new_tata 88 文件 (留 20 文件作同场次 held-out)
  跨场次验证/选阈值: tata (88 文件, 2026-12-14 另一场次)
  测试:  今晚 7 文件 (2026-12-24 新场次, cv_csi/test)
  特征:  每链路 L2 归一化后的帧间幅度差分 |diff|, 因果滑窗统计
           - W=20 帧 (1s) 逐通道 mean|diff|  (192 维)
           - W=20 的逐链路均值 (4 维)
           - W=10/20/40 的能量标量 + W=20/40 的时序 std (若干维)
  模型:  LogisticRegression 与 MLP(64) 对比
  指标:  帧级 AUROC; 概率阈值分段后的变化点 F1(±1s), 段 F1, 段时长 MAE, 帧 IoU
  对照:  无模型能量阈值 (上轮): 今晚 AUROC 0.70 / 变化点 F1 0.343 / 段 F1 0.507 / 时长 MAE 4.3s
"""
import json
import os.path as osp
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_test_session_reg as R         # noqa: E402
import diag_posture_change_energy as D   # noqa: E402
import diag_posture_change_sweep as SW   # noqa: E402

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
TATA = r'D:\WiFi-CSI\cv_csi\tata'
GT_DEV_THR = 0.03
WMAX = 40          # 最大因果窗 (2 s), 前 39 帧不出预测
TRAIN_STRIDE = 5


def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode='same')


def win_means(a, W, ends):
    """a: (T,D); 返回窗口 [ends-W+1, ends] 的均值 (N,D)."""
    cs = np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)], 0)
    return (cs[ends + 1] - cs[ends + 1 - W]) / W


def build_features(csi):
    """返回 (ends, feat, absdiff_energy) —— ends 为出特征的帧索引."""
    diff = T.make_feature(csi, 'diff', 'perlink')          # (T,192)
    a = np.abs(diff)
    e = (diff ** 2).mean(axis=1)                          # (T,) 能量
    Tn = len(csi)
    ends = np.arange(WMAX - 1, Tn)
    f20 = win_means(a, 20, ends)                          # (N,192)
    pl20 = f20.reshape(len(ends), 4, 48).mean(-1)         # (N,4) 逐链路
    feats = [f20, pl20]
    for W in (10, 20, 40):
        em = win_means(e[:, None], W, ends)[:, 0]
        feats.append(np.log(em + 1e-6)[:, None])
    for W in (20, 40):
        em = win_means(e[:, None], W, ends)[:, 0]
        e2 = win_means((e ** 2)[:, None], W, ends)[:, 0]
        sd = np.sqrt(np.maximum(e2 - em ** 2, 0))
        feats.append(np.log(sd + 1e-6)[:, None])
    X = np.concatenate(feats, axis=1).astype('float32')
    return ends, X, e


def label_for(rec, REF, ends):
    """返回 (标签: dev_state, motion, dev_s, spd_s, ts_used)."""
    ts = rec['ts']; kps = rec['kps']; vis = rec['vis']
    n = len(ts); fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
    k = max(3, int(round(1.0 * fps)) | 1)
    ref = REF[rec['subject']]
    d = np.linalg.norm(kps - ref[None], axis=-1)
    m = vis >= 0.5
    dev = np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)
    step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=-1)
    spd = np.where(m, step, 0).sum(1) / np.maximum(m.sum(1), 1)
    dev_s = smooth(dev, k); spd_s = smooth(spd, k)
    lo = float(np.percentile(spd_s, 10)); hi = float(np.percentile(spd_s, 95))
    thr_m = lo + 0.35 * (hi - lo)
    y_dev = (dev_s[ends] > GT_DEV_THR).astype(np.int8)
    y_mot = (spd_s[ends] > thr_m).astype(np.int8)
    return y_dev, y_mot, dev_s, spd_s, ts


def predict_proba(model, scaler, X):
    Z = scaler.transform(X)
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(Z)[:, 1]
    return model.decision_function(Z)


def eval_probs(probs_list, recs, REF, ends_list, ydev_list, thr):
    """逐文件分段评估: 用同一概率阈值 -> masks -> 变化点/段/时长/IoU."""
    rows = []
    for i, r in enumerate(recs):
        ts = r['ts']; ends = ends_list[i]
        p = probs_list[i]
        y = ydev_list[i]
        ts_used = ts[ends]
        gmask = y.astype(bool)
        pmask = p > thr
        gsegs = SW.segs(gmask, ts_used, 0.5, 1.0)
        psegs = SW.segs(pmask, ts_used, 0.5, 1.0)
        m = SW.eval_pair(psegs, gsegs, pmask, gmask, tol=1.0)
        m['file'] = r['file']
        m['auroc'] = D.roc_auc(p, y)
        rows.append(m)
    return rows


def summarize(rows, tag):
    print('\n===== %s (%d 文件) =====' % (tag, len(rows)), flush=True)
    for key in ('auroc', 'cp_f1', 'cp_mae', 'seg_f1', 'seg_prec', 'seg_rec', 'dur_mae', 'frame_iou'):
        v = [x[key] for x in rows if np.isfinite(x[key])]
        if v:
            print('  %-10s mean %.3f  median %.3f' % (key, float(np.mean(v)), float(np.median(v))), flush=True)


def train_eval(recs, X_by, y_by, tag, model_cls):
    Xtr = np.concatenate([X_by[i][::TRAIN_STRIDE] for i in range(len(recs))], 0)
    ytr = np.concatenate([y_by[i][::TRAIN_STRIDE] for i in range(len(recs))], 0)
    sc = StandardScaler().fit(Xtr)
    Z = sc.transform(Xtr)
    model = model_cls()
    model.fit(Z, ytr)
    print('\n训练完成 [%s] samples=%d pos=%.3f' % (tag, len(ytr), float(ytr.mean())), flush=True)
    return model, sc


def main():
    print('加载数据 ...', flush=True)
    new_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(new_recs)
    tata_recs = T.load_records(TATA)
    test_recs = R.load_new_records()

    def prep(recs):
        out = []
        for r in recs:
            ends, X, e = build_features(r['csi'])
            y_dev, y_mot, dev_s, spd_s, ts = label_for(r, REF, ends)
            out.append(dict(end=ends, X=X, y_dev=y_dev, y_mot=y_mot, e=e, ts=ts))
        return out

    print('提取特征 (new_tata %d, tata %d, tonight %d) ...' % (
        len(new_recs), len(tata_recs), len(test_recs)), flush=True)
    P_new = prep(new_recs)
    P_tata = prep(tata_recs)
    P_test = prep(test_recs)

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(new_recs))
    hold = set(perm[:20].tolist())
    tr_idx = [i for i in range(len(new_recs)) if i not in hold]
    ho_idx = sorted(hold)

    def take(P, idx):
        return [P[i] for i in idx]

    models = {
        'logreg': lambda: LogisticRegression(max_iter=2000, C=0.5),
        'mlp64': lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=200,
                                       early_stopping=True, n_iter_no_change=10, random_state=0),
    }

    def acc_of(probs, ys):
        return float(np.mean(np.concatenate([(p > 0.5).astype(int) == y for p, y in zip(probs, ys)])))
    results = {}
    for target, ykey in (('dev_state', 'y_dev'), ('motion', 'y_mot')):
        for mname, mcls in models.items():
            tag = '%s_%s' % (target, mname)
            tr = take(P_new, tr_idx)
            ho = take(P_new, ho_idx)
            model, sc = train_eval(tr, [x['X'] for x in tr], [x[ykey] for x in tr], tag, mcls)
            # 概率
            def probs_for(P):
                return [predict_proba(model, sc, x['X']) for x in P]
            p_ho = probs_for(ho)
            p_tata = probs_for(P_tata)
            p_test = probs_for(P_test)
            print('  train acc %.3f | new_ho acc %.3f | tata acc %.3f | test acc %.3f' % (
                model.score(sc.transform(np.concatenate([x['X'][::TRAIN_STRIDE] for x in tr], 0)),
                            np.concatenate([x[ykey][::TRAIN_STRIDE] for x in tr], 0)),
                acc_of(p_ho, [x[ykey] for x in ho]),
                acc_of(p_tata, [x[ykey] for x in P_tata]),
                acc_of(p_test, [x[ykey] for x in P_test]),
            ), flush=True)
            # 在 tata (跨场次 val) 上选阈值 (按变化点 F1 均值)
            best_thr, best_f1 = 0.5, -1
            for thr in np.arange(0.10, 0.91, 0.05):
                rows = eval_probs(p_tata, tata_recs, REF, [x['end'] for x in P_tata],
                                  [x['y_dev'] for x in P_tata], thr)
                f1 = float(np.nanmean([x['cp_f1'] for x in rows]))
                if f1 > best_f1:
                    best_f1, best_thr = f1, float(thr)
            print('  选中阈值 (tata 跨场次 val, cpF1): %.2f (tata cpF1 %.3f)' % (best_thr, best_f1), flush=True)
            rows_ho = eval_probs(p_ho, [new_recs[i] for i in ho_idx], REF,
                                 [x['end'] for x in ho], [x['y_dev'] for x in ho], best_thr)
            rows_tata = eval_probs(p_tata, tata_recs, REF, [x['end'] for x in P_tata],
                                   [x['y_dev'] for x in P_tata], best_thr)
            rows_test = eval_probs(p_test, test_recs, REF, [x['end'] for x in P_test],
                                   [x['y_dev'] for x in P_test], best_thr)
            summarize(rows_ho, tag + ' / new_tata held-out 20 文件 (同场次)')
            summarize(rows_tata, tag + ' / tata (跨场次)')
            summarize(rows_test, tag + ' / 今晚 7 文件 (跨场次)')
            results[tag] = dict(thr=best_thr, ho=rows_ho, tata=rows_tata, test=rows_test)
            if target == 'dev_state' and mname == 'mlp64':
                print('\n今晚逐文件 (%s):' % tag, flush=True)
                for x in rows_test:
                    print('  %-8s AUROC %.3f | 变化点F1 %.2f mae %.2fs | 段F1 %.2f | 时长MAE %.2fs | IoU %.2f' % (
                        x['file'], x['auroc'], x['cp_f1'], x['cp_mae'], x['seg_f1'], x['dur_mae'], x['frame_iou']), flush=True)

    with open(osp.join(RES, 'posture_change_detector.json'), 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=float)
    print('\n已保存 posture_change_detector.json', flush=True)


if __name__ == '__main__':
    main()
