"""AX210 (tata) 数据到底有没有动作信号? 一次跑完, 只出 4 个决定性数字。

不看 PCK, 只看物理量:
  1) 能量比: 动作帧 CSI 波动 / 静止帧 CSI 波动
  2) 帧级相关: |CSI 变化| vs |姿态变化| 的相关系数
  3) 跨被试动作分类: RF 训练 subject1+2 -> 测试 subject3 (用winsor特征)
  4) 跨被试姿态"变化量"回归: 预测窗口内姿态位移, 而不是绝对姿态

(4) 是关键: 绝对姿态被均值先验主导, 变化量才反映"看没看懂动作"。
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from train_wiflow_ax210_v2 import (load_records, split_scheme_b, fit_preprocessing,
                                   motion_bouts)

DATA = r"D:\WiFi-CSI\cv_csi\tata"


def frame_energy(csi):
    """逐帧 CSI 幅值能量 (相对整段中位基线)。"""
    amp = np.maximum(csi, 0)
    return np.sqrt((amp ** 2).mean(axis=1))


def main():
    recs = load_records(DATA)
    tr, va, te = split_scheme_b(recs)
    print("记录 %d (train %d / val %d / test %d)" % (len(recs), len(tr), len(va), len(te)))
    print("平均 fps %.1f, 平均帧数 %.0f" % (np.mean([r["fps"] for r in recs]),
                                           np.mean([len(r["log"]) for r in recs])))

    # ---------- 1) 能量比 + 2) 帧级相关 ----------
    ratios, corrs, csi_changes = [], [], []
    for r in recs:
        log = r["log"]
        e = frame_energy(log)
        base = np.median(e)
        # 姿态运动量
        kps = r["original_kps"]
        vis = r["vis"]
        step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
        adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
        motion = np.where(adj, step, 0).mean(axis=1)
        # CSI 变化量
        dcs = np.abs(np.diff(e)) * base
        m = min(len(motion), len(dcs))
        if m < 10:
            continue
        mo, dc = motion[:m], dcs[:m]
        # 动作段 vs 静止段
        bouts = r["bouts"]
        act_mask = np.zeros(len(mo), bool)
        for a, b in bouts:
            act_mask |= (mo * 0 + 1) > 0  # placeholder
        # 用 motion 自身分位切
        thr = np.percentile(mo, 75)
        hi = mo >= thr
        lo = mo <= np.percentile(mo, 40)
        if hi.sum() > 3 and lo.sum() > 3:
            ratios.append(dc[hi].mean() / max(dc[lo].mean(), 1e-9))
        if dc.std() > 1e-12 and mo.std() > 1e-12:
            corrs.append(np.corrcoef(dc, mo)[0, 1])
        csi_changes.append(dc.mean())

    print()
    print("=== 1) 能量比 (动作帧 CSI 波动 / 静止帧) ===")
    print("  中位 %.3f   均值 %.3f   (n=%d 记录)" %
          (np.median(ratios), np.mean(ratios), len(ratios)))
    print("  >1.2 视为有可检出信号")
    print()
    print("=== 2) 帧级相关 |dCSI| vs |dPose| ===")
    print("  中位 %+.3f   均值 %+.3f   (n=%d)" %
          (np.median(corrs), np.mean(corrs), len(corrs)))
    print("  |r|>0.2 视为有信号")

    # ---------- 3) 跨被试动作分类 ----------
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    def feats(r, start, end, norm="winsor"):
        seg = r["log"][start:end + 1]
        if norm == "winsor":
            mu = seg.mean(axis=0, keepdims=True)
            sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
            sn = (seg - mu) / sd
        else:
            sn = seg
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0)])

    def build(recs_, win_s=2.0, stride_s=0.25, bout=True):
        X, Y, S = [], [], []
        for r in recs_:
            n = len(r["log"])
            w = int(round(win_s * r["fps"]))
            st = max(1, int(round(stride_s * r["fps"])))
            for i0 in range(0, n - w + 1, st):
                end = i0 + w - 1
                if bout and r["bouts"]:
                    tm = float(r["ts"][end] - r["ts"][0])
                    if not any(a - .15 <= tm <= b + .15 for a, b in r["bouts"]):
                        continue
                X.append(feats(r, i0, end))
                Y.append(r["action"])
                S.append(r["subject"])
        return np.asarray(X), np.asarray(Y), np.asarray(S)

    Xtr, Ytr, Str = build(tr)
    Xte, Yte, Ste = build(te)
    sc = StandardScaler().fit(Xtr)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(sc.transform(Xtr), Ytr)
    acc = rf.score(sc.transform(Xte), Yte)
    import collections
    maj = collections.Counter(Yte).most_common(1)[0][0]
    print()
    print("=== 3) 跨被试动作分类 (train s1+s2 -> test s3) ===")
    print("  窗口 %d/%d  RF 准确率 %.1f%% (多数类基线 %.1f%%)"
          % (len(Xtr), len(Xte), acc * 100,
             100 * (Yte == maj).mean()))
    # 身份泄漏
    rf2 = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf2.fit(sc.transform(Xtr), Str)
    print("  同一批特征预测受试者: %.1f%% (身份泄漏上限)"
          % (100 * rf2.score(sc.transform(Xte), Ste)))

    # ---------- 4) 跨被试姿态"变化量"回归 ----------
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.ensemble import RandomForestRegressor

    def build_delta(recs_, win_s=2.0, stride_s=0.25, bout=True):
        X, D, S = [], [], []
        for r in recs_:
            n = len(r["log"])
            w = int(round(win_s * r["fps"]))
            st = max(1, int(round(stride_s * r["fps"])))
            for i0 in range(0, n - w + 1, st):
                end = i0 + w - 1
                if bout and r["bouts"]:
                    tm = float(r["ts"][end] - r["ts"][0])
                    if not any(a - .15 <= tm <= b + .15 for a, b in r["bouts"]):
                        continue
                kp = r["kps"]
                m0 = r["label_mask"][i0]
                m1 = r["label_mask"][end]
                if not (m0.any() and m1.any()):
                    continue
                good = m0 & m1
                if good.sum() < 5:
                    continue
                d = (kp[end] - kp[i0])[good]
                X.append(feats(r, i0, end))
                D.append(d)
                S.append(r["subject"])
        return X, D, S

    Xd, Dd, Sd = build_delta(tr)
    Xde, Dde, Sde = build_delta(te)
    if len(Xd) > 30 and len(Xde) > 10:
        scd = StandardScaler().fit(Xd)
        reg = MultiOutputRegressor(RandomForestRegressor(n_estimators=200,
                                                          random_state=42, n_jobs=-1))
        reg.fit(scd.transform(Xd), Dd)
        pred = reg.predict(scd.transform(Xde))
        gt = np.asarray(Dde)
        err = np.linalg.norm(pred - gt, axis=1)
        zero = np.linalg.norm(gt, axis=1)          # 预测"没动"
        print()
        print("=== 4) 跨被试 姿态变化量回归 (窗口首->末) ===")
        print("  窗口 %d/%d" % (len(Xd), len(Xde)))
        print("  模型误差 %.4f   '完全不动'基线误差 %.4f   比值 %.2f"
              % (err.mean(), zero.mean(), err.mean() / max(zero.mean(), 1e-9)))
        print("  <1.0 表示模型学到了动作位移")
    else:
        print()
        print("=== 4) 变化量样本不足 (%d/%d), 跳过 ===" % (len(Xd), len(Xde)))


if __name__ == "__main__":
    main()
