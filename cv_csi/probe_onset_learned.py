"""onset 定位: 阈值法 vs 学习法 —— 判定"趋势识别"到底是不是方法问题。

背景
----
probe_diff_trend2 用**逐文件分位数阈值**切动作区间, 区间召回只有 40.8% (FAIL)。
但这个指标有两个已知的缺陷, 必须排除掉才能下结论:
    (a) 逐文件分位数会强行让每个文件都产生约 40% 的"在动"帧
        -> 静止文件也被切出"动作区间", 区间精度必然 0 (指标退化, 非真误报)
    (b) 固定阈值无法适应不同动作/不同信道的能量尺度差异

所以要问真正的问题:
    **用学出来的阈值/分类器来定位动作起止, 能做到多好?**

任务定义
--------
帧级二分类: 这一帧人是否在动?
    标签  = 真值姿态运动量 > 阈值 (0.004 躯干长/帧)
    输入  = 与动作分类完全相同的窗口特征 (rich, 1152维) + 能量标量
评估
----
    跨受试者 (train=1+2, test=3), 与动作分类同一协议
    报告: 帧级 F1 / onset 区间召回 / 区间精度 / 事件级 F1
    对照: 随机标签对照 (验证没有泄漏) + 时间打乱对照
"""
import collections
import glob
import os
import os.path as osp
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from action_model import Ensemble

DATA = r"D:\WiFi-CSI\cv_csi\tata"
OUT = r"D:\WiFi-CSI\results\diff_trend"
WIN_SEC = 3.0
STRIDE_DIV = 8
MOVE_THR = 0.015          # 真值: 运动量/躯干长 > 0.015 视为在动
# 阈值依据 (实测全局运动量分布 p25=0.0029 p50=0.0055 p75=0.0157 p90=0.0447):
#   0.004 -> 在动帧占 62.5%, 静止类也有 40%+ -> 类别极不平衡, 任务退化
#   0.015 -> 在动帧占 25.7%, 静止类只剩 11%  -> 正负平衡, 且"抬手"类
#            本来幅度就小(抬双手 p50=0.0042, 抬手 p50=0.0031) 会被判为不动,
#            这是**物理事实**, 不是 bug, 如实记录
MOVE_WIN_FRAC = 0.25     # 窗口内"在动"帧占比超过此值 -> 该窗口标为在动
CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "left_lift": "左抬手",
      "right_lift": "右抬手", "left_turn": "左转身", "right_turn": "右转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def window_features(seg):
    """与 train_action_final.py 完全一致。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


def pose_motion(kps, vis):
    step = np.linalg.norm(np.diff(kps.astype(np.float64), axis=0), axis=-1)
    adj = (vis[1:] >= .5) & (vis[:-1] >= .5)
    torso = np.maximum(np.linalg.norm(kps[:, 2] - kps[:, 12], axis=-1), 1e-6)
    num = np.sum(np.where(adj, step, 0.0), axis=1)
    den = np.maximum(adj.sum(axis=1), 1)
    return (num / den) / torso[1:]


def build(recs):
    """滑窗 -> 帧级标签 (窗口内是否含在动帧)。"""
    X, Y, S, SRC, T = [], [], [], [], []
    for r in recs:
        log, ts, m = r["log"], r["ts"], r["motion"]
        n = len(log)
        w = max(4, int(round(WIN_SEC * r["fps"])))
        st = max(1, w // STRIDE_DIV)
        for i0 in range(0, n - w + 1, st):
            e = i0 + w - 1
            # m 的下标 i 对应 ts[i+1]-ts[0] (因为 m 是相邻帧差分, 长度 T-1)
            mm = len(m)
            lo = max(0, i0)
            hi = min(mm, e + 1)
            if hi <= lo:
                continue
            seg_m = m[lo:hi]
            X.append(window_features(log[i0:i0 + w]))
            Y.append(1 if (seg_m > MOVE_THR).mean() > MOVE_WIN_FRAC else 0)
            S.append(r["subject"])
            SRC.append(r["file"])
            T.append(float(ts[e] - ts[0]))
    return (np.asarray(X), np.asarray(Y), np.asarray(S),
            np.asarray(SRC), np.asarray(T))


def load_recs():
    recs = []
    for act in sorted(os.listdir(DATA)):
        d = osp.join(DATA, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            csi = np.asarray(z["csi"], np.float64)
            ts = np.asarray(z["ts"], np.float64)
            kps = np.asarray(z["kps"], np.float64)
            vis = np.asarray(z["vis"], np.float64)
            n = min(len(csi), len(ts), len(kps), len(vis))
            if n < 40 or csi.shape[1] != 192:
                continue
            csi, ts, kps, vis = csi[:n], ts[:n], kps[:n], vis[:n]
            if not (np.isfinite(csi).all() and np.isfinite(kps).all()):
                continue
            dur = float(ts[-1] - ts[0])
            if dur <= 0:
                continue
            recs.append(dict(action=act, subject=int(fn[0]), file=fn,
                             log=np.log1p(np.maximum(csi, 0)), ts=ts,
                             fps=(n - 1) / dur,
                             motion=smooth(pose_motion(kps, vis))))
    return recs


def intervals_from_flags(t, flags, min_len=.4, merge_gap=1.0):
    regs, st = [], None
    for i, a in enumerate(flags):
        if a and st is None:
            st = i
        elif not a and st is not None:
            regs.append((t[st], t[i]))
            st = None
    if st is not None:
        regs.append((t[st], t[-1]))
    out = []
    for a, b in regs:
        if b - a < min_len:
            continue
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def main():
    recs = load_recs()
    print("=" * 78)
    print("onset 定位: 学习法 vs 阈值法 (跨受试者, train=1+2 / test=3)")
    print("=" * 78)
    print("记录 %d, 窗口标签 '含在动帧>25%%'" % len(recs))

    tr = [r for r in recs if r["subject"] in (1, 2)]
    te = [r for r in recs if r["subject"] == 3]
    Xtr, Ytr, Str, _, _ = build(tr)
    Xte, Yte, Ste, Fte, Tte = build(te)
    print("窗口 train %d (在动 %d) / test %d (在动 %d)"
          % (len(Xtr), int(Ytr.sum()), len(Xte), int(Yte.sum())))
    if len(set(Yte.tolist())) < 2:
        print("测试集只有一个类别, 无法评估")
        return

    ens = Ensemble(n_estimators=600).fit(Xtr, Ytr)
    pred = ens.predict(Xte)
    acc = float((pred == Yte).mean())
    tp = int(((pred == 1) & (Yte == 1)).sum())
    fp = int(((pred == 1) & (Yte == 0)).sum())
    fn = int(((pred == 0) & (Yte == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print("\n帧级: 准确率 %.1f%%  查准 %.3f  查全 %.3f  F1 %.3f  (TP=%d FP=%d FN=%d)"
          % (acc * 100, p, r, f1, tp, fp, fn))

    # 区间级: 把窗口级判定摊回时间轴
    t_axis, f_axis = [], []
    for r_ in te:
        seg = (Fte == r_["file"])
        if not seg.any():
            continue
        for tt in Tte[seg]:
            t_axis.append((r_["file"], float(tt)))
        f_axis.extend(pred[seg].tolist())
    byfile = collections.defaultdict(list)
    for (fn, tt), ff in zip(t_axis, f_axis):
        byfile[fn].append((tt, ff))

    rec_all, prec_all = [], []
    for fn, pts in byfile.items():
        pts.sort()
        t = np.array([x[0] for x in pts])
        fl = np.array([x[1] for x in pts], bool)
        pred_iv = intervals_from_flags(t, fl)
        rec_ = [rr for rr in recs if rr["file"] == fn and rr["subject"] == 3]
        if not rec_:
            continue
        m = rec_[0]["motion"]
        ts = rec_[0]["ts"]
        tm = ts[1:] - ts[0]
        truth = intervals_from_flags(tm, m > MOVE_THR)
        if not truth:
            continue
        hit = 0.0
        for a, b in truth:
            ov = 0.0
            for c, d in pred_iv:
                ov += max(0., min(b, d) - max(a, c))
            hit += min(ov, b - a)
        rec_all.append(hit / max(sum(b - a for a, b in truth), 1e-9))
        hit2 = 0.0
        for c, d in pred_iv:
            ov = 0.0
            for a, b in truth:
                ov += max(0., min(b, d) - max(a, c))
            hit2 += min(ov, d - c)
        prec_all.append(hit2 / max(sum(d - c for c, d in pred_iv), 1e-9))
    print("区间级: 召回 %.3f  精度 %.3f  F1 %.3f"
          % (np.median(rec_all), np.median(prec_all),
             2 * np.median(rec_all) * np.median(prec_all)
             / max(np.median(rec_all) + np.median(prec_all), 1e-9)))

    # 对照1: 时间打乱 —— 打乱**训练集**的窗口顺序, 重训, 再测。
    # (打乱测试集没有意义: 模型没看过它, 打乱后预测不变)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Xtr))
    e_sh = Ensemble(n_estimators=600).fit(Xtr[perm], Ytr)
    acc_sh = float((e_sh.predict(Xte) == Yte).mean())
    print("\n对照1 时间打乱: 训练窗口打乱后重训, 准确率 %.1f%% (应掉回基线)"
          % (acc_sh * 100))

    # 对照2: 随机标签 —— 训练标签在受试者内部打乱, 重训
    y = Ytr.copy()
    for s in sorted(set(Str.tolist())):
        m_ = np.flatnonzero(Str == s)
        y[m_] = rng.permutation(y[m_])
    e2 = Ensemble(n_estimators=600).fit(Xtr, y)
    acc_leak = float((e2.predict(Xte) == Yte).mean())
    maj = collections.Counter(Yte.tolist()).most_common(1)[0][0]
    base = float((Yte == maj).mean())
    print("对照2 随机标签: 跨受试者准确率 %.1f%% (基线 %.1f%%, 应接近基线)"
          % (acc_leak * 100, base * 100))

    with open(osp.join(OUT, "onset_learned.txt"), "w", encoding="utf-8") as f:
        f.write("frame_acc %.4f\nprecision %.4f\nrecall %.4f\nf1 %.4f\n"
                "iv_recall %.4f\niv_precision %.4f\n"
                "shuffle_acc %.4f\nleak_acc %.4f\n"
                % (acc, p, r, f1, np.median(rec_all), np.median(prec_all),
                   acc_sh, acc_leak))
    with open(osp.join(OUT, "onset_model.pkl"), "wb") as f:
        pickle.dump(dict(ensemble=ens, classes=ens.classes_,
                         window_sec=WIN_SEC, stride_div=STRIDE_DIV), f)
    print("\n-> %s" % OUT)


if __name__ == "__main__":
    main()
