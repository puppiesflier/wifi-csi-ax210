"""同一批窗口上对比: 浅层模型 vs 深度模型(WiFlow backbone)。

若浅层能明显超过静态/打乱基线而深度不能, 说明问题在 backbone 的
时间维池化(官方数据窗口 ~20ms 无害, 本批 2 秒窗口 = 40 帧会抹平),
而不是数据里没有信号。

三种浅层:
  A. RF 分类 (动作类别)      -> 证明信号存在
  B. RF/Ridge 回归 (姿态坐标) -> 直接与 WiFlow 比 PCK@20
  C. Ridge 用**打乱**输入    -> 反事实基线
"""
import collections
import json
import os
import os.path as osp
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from train_wiflow_ax210_v2 import (load_records, split_scheme_b, fit_preprocessing,
                                   mean_pose_for_mode, SeqDataset, metric_summary)

DATA = r"D:\WiFi-CSI\cv_csi\tata"
rng = np.random.default_rng(42)


def canon(k, v):
    m = (v >= .5) & np.isfinite(k).all(-1) & np.any(k != 0, axis=-1)
    sc = np.linalg.norm(k[:, 2] - k[:, 12], axis=-1)
    anchors = m[:, 8] & m[:, 2] & m[:, 12] & (sc > .05)
    s = np.where(anchors, .218 / np.maximum(sc, .05), 1.0)[:, None, None]
    return .3 + (k - k[:, 8:9]) * s, m & anchors[:, None]


def feats(r, start, end):
    seg = r['log'][start:end + 1]
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    return np.concatenate([sn.mean(0), sn.std(0), np.abs(np.diff(sn, axis=0)).mean(0)])


def build(ds, mode="real"):
    X, Y, S, M = [], [], [], []
    for ri, start, end in ds.samples:
        r = ds.records[ri]
        if mode == "real":
            f = feats(r, start, end)
        elif mode == "static":
            seg = np.tile(r['baseline'], (end - start + 1, 1))
            mu = r['log'][start:end + 1].mean(axis=0, keepdims=True)
            sd = np.maximum(r['log'][start:end + 1].std(axis=0, keepdims=True), .01)
            sn = (seg - mu) / sd
            f = np.concatenate([sn.mean(0), sn.std(0),
                                np.abs(np.diff(sn, axis=0)).mean(0)])
        else:  # shuffle
            seg = r['log'][start:end + 1][rng.permutation(end - start + 1)]
            mu = seg.mean(axis=0, keepdims=True)
            sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
            sn = (seg - mu) / sd
            f = np.concatenate([sn.mean(0), sn.std(0),
                                np.abs(np.diff(sn, axis=0)).mean(0)])
        kps = r['kps'][start:end + 1]
        msk = r['label_mask'][start:end + 1]
        tgt = (np.where(msk[..., None], kps, 0).sum(0) /
               np.maximum(msk.sum(0)[:, None], 1)).astype(np.float32)
        X.append(f); Y.append(tgt); S.append(r['subject']); M.append(msk.any(axis=0))
    return np.asarray(X), np.asarray(Y), np.asarray(S), np.asarray(M)


def main():
    records = load_records(DATA)
    train_recs, val_recs, test_recs = split_scheme_b(records)
    prep = fit_preprocessing(train_recs)
    kw = dict(input_norm="winsor", label_mode="last")
    ds_tr = SeqDataset(train_recs, prep, 2.0, 0.25, True, **kw)
    ds_te = SeqDataset(test_recs, prep, 2.0, 0.25, True, **kw)

    Xtr, Ytr, Str, Mtr = build(ds_tr, "real")
    Xte, Yte, Ste, Mte = build(ds_te, "real")
    Xte_st, _, _, _ = build(ds_te, "static")
    Xte_sh, _, _, _ = build(ds_te, "shuffle")
    A_tr = np.array([ds_tr.records[ri]['action'] for ri, _, _ in ds_tr.samples])
    A_te = np.array([ds_te.records[ri]['action'] for ri, _, _ in ds_te.samples])

    print("训练窗口 %d, 测试窗口 %d, 特征 %d 维\n" % (len(Xtr), len(Xte), Xtr.shape[1]))

    # ---------- A. 动作分类 ----------
    print("=== A. 动作分类 (受试者2 训练 -> 受试者3 测试) ===")
    sc = StandardScaler().fit(Xtr)
    rf = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
    rf.fit(sc.transform(Xtr), A_tr)
    acc = rf.score(sc.transform(Xte), A_te)
    acc_st = rf.score(sc.transform(Xte_st), A_te)
    acc_sh = rf.score(sc.transform(Xte_sh), A_te)
    maj = collections.Counter(A_tr).most_common(1)[0][0]
    base = float((A_te == maj).mean())
    print("  真实 CSI   %.1f%%" % (acc * 100))
    print("  静态基线   %.1f%%  (反事实1)" % (acc_st * 100))
    print("  时间打乱   %.1f%%  (反事实2)" % (acc_sh * 100))
    print("  多数类基线 %.1f%%" % (base * 100))
    print("  门槛: Δ真实-静态 %+.1f%% | Δ真实-打乱 %+.1f%% -> %s"
          % ((acc - acc_st) * 100, (acc - acc_sh) * 100,
             "PASS" if acc - acc_sh > .10 else "FAIL"))

    # ---------- B. 姿态回归 ----------
    print("\n=== B. 姿态回归 (PCK@20) ===")
    # RF 回归: 逐关键点
    pred_rf = np.zeros_like(Yte)
    for k in range(15):
        good = Mtr[:, k]
        if good.sum() < 10:
            continue
        m = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
        m.fit(Xtr[good], Ytr[good, k])
        pred_rf[:, k] = m.predict(Xte)
    met_rf = metric_summary(pred_rf, Yte, Mte)
    print("  RF 回归       PCK@20 %.4f  MPJPE %.4f" % (met_rf['pck20'], met_rf['mpjpe']))

    ridge = Ridge(alpha=10.0)
    ridge.fit(sc.transform(Xtr), Ytr.reshape(len(Ytr), -1))
    pred_rg = ridge.predict(sc.transform(Xte)).reshape(Yte.shape)
    met_rg = metric_summary(pred_rg, Yte, Mte)
    print("  Ridge 回归    PCK@20 %.4f  MPJPE %.4f" % (met_rg['pck20'], met_rg['mpjpe']))

    # 反事实
    pred_rf_st = np.zeros_like(Yte)
    for k in range(15):
        good = Mtr[:, k]
        if good.sum() < 10:
            continue
        m = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
        m.fit(Xtr[good], Ytr[good, k])
        pred_rf_st[:, k] = m.predict(Xte_st)
    met_rf_st = metric_summary(pred_rf_st, Yte, Mte)
    print("  RF 回归(静态基线输入) PCK@20 %.4f  MPJPE %.4f" % (met_rf_st['pck20'], met_rf_st['mpjpe']))
    print("  门槛: Δ真实-静态 %+.4f -> %s"
          % (met_rf['pck20'] - met_rf_st['pck20'],
             "PASS" if met_rf['pck20'] - met_rf_st['pck20'] > .02 else "FAIL"))

    print("\n=== 结论 ===")
    if acc - acc_sh > .10 and met_rf['pck20'] - met_rf_st['pck20'] > .02:
        print("  浅层模型能明显超过两条反事实基线 -> CSI 有动作信号,")
        print("  问题在 WiFlow backbone 的时间维池化 (2秒窗口被平均掉)")
    else:
        print("  浅层模型也超不过反事实基线 -> 需重新审视信号来源")

    json.dump(dict(rf_action_acc=acc, rf_action_static=acc_st, rf_action_shuffle=acc_sh,
                   rf_action_base=base, rf_pose_pck=met_rf['pck20'],
                   rf_pose_static_pck=met_rf_st['pck20'],
                   ridge_pck=met_rg['pck20']),
              open(r"D:\WiFi-CSI\cv_csi\shallow_result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
