"""v2: 修正躯干角 + 深挖"位置即动作"的混杂问题。

v1 的错误
---------
这批数据的 kps 的 y 坐标为负 (图像坐标向下为正被翻转了), 所以:
    站立 -> neck-pelvis 向量朝上 (y 负) -> arctan2 给出 ~179 度
    躺下 -> 躯干水平 -> ~90 度
我用了 "<60 度 = 躺下" 的阈值, 完全反了。正确阈值是 ~90 度。

v1 另一个重要发现
------------------
"只用 (Pelvis_x, Pelvis_y) 预测动作" test 准确率 0.2955, 多数类只有 0.1082
-> **位置本身就能区分动作**。

这有两种解释, 后果完全不同:
  (a) 混杂: 每个动作是**分开录制**的, 人在画面里的位置/朝向可能与动作
      绑定 (比如做"躺下"时人躺的画面区域, 做"抬手"时站的位置)。
      -> 那么"位置能预测动作"是**录制协议的伪影**, 不是 CSI 的功劳。
      -> 之前的动作分类准确率里有一部分是在认位置。
  (b) 真实: 空间位置确实携带动作信息 (老师建议的第二条)。

必须分清。办法: 看**同一动作内**位置的变化, 以及位置与 CSI 的关系:
  * 若位置在同一动作内也大幅变化 (人动来动去), 但位置仍能预测动作 -> 是伪影
  * 若位置的组间间距 >> 组内波动, 说明人几乎没动 -> 位置即动作标签

v1 已算出: 组内波动 0.0963 | 组间间距 0.1932 | 比值 2.01
  -> 组间只是组内的 2 倍, 说明人**确实动了**, 位置不是唯一决定因素。

本脚本进一步:
  1. 修正躯干角, 重测"躺下 vs 其余"的可分性
  2. 位置混杂的量化: 按动作分组看位置分布, 算"位置单独能预测动作"的准确率
     vs "去掉位置(只用相对姿态)能预测动作"的准确率
  3. 老师建议的第二条: CSI 热力图 / 空间自由度
     -> CSI 的 4 条链路 x 48 tone 的**空间分布**变化, 能否反映人的位置?
     -> 分组敏感度: 哪条链路对"位置"最敏感
"""
import collections
import json
import os.path as osp
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
from ax210_data import load_records, split_scheme_b, ACTION_CN

np.set_printoptions(precision=3, suppress=True)


def torso_angle(kps):
    """躯干倾角 (度): 站立 ~179, 躺平 ~90。这批数据 y 坐标为负。"""
    v = kps[:, 0] - kps[:, 8]          # Neck - Pelvis
    return np.abs(np.degrees(np.arctan2(v[:, 0], v[:, 1])))


def win_feats(r, s, e):
    seg = r['X'][s:e + 1]
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    return np.concatenate([sn.mean(axis=0), sn.std(axis=0),
                           np.abs(np.diff(sn, axis=0)).mean(axis=0)
                           if len(sn) > 1 else np.zeros(seg.shape[1])])


def build(recs_, window_sec=2.0, stride_sec=0.25):
    F, ANG, POS, ACT, SUBJ = [], [], [], [], []
    for r in recs_:
        ts = r['ts']
        fps = (len(ts) - 1) / float(ts[-1] - ts[0])
        w = max(4, int(round(window_sec * fps)))
        st = max(1, int(round(stride_sec * fps)))
        for s in range(0, len(ts) - w + 1, st):
            e = s + w - 1
            if np.diff(ts[s:e + 1]).max() > 0.5:
                continue
            if not r['label_mask'][e].any():
                continue
            F.append(win_feats(r, s, e))
            ANG.append(float(torso_angle(r['original_kps'][e:e + 1])[0]))
            POS.append(r['original_kps'][e, 8].astype(np.float64))
            ACT.append(r['action'])
            SUBJ.append(r['subject'])
    return (np.asarray(F, np.float32), np.asarray(ANG), np.asarray(POS),
            np.asarray(ACT), np.asarray(SUBJ))


def main():
    recs = load_records(source="20fps", feature="mag")
    tr_recs, va_recs, te_recs = split_scheme_b(recs)

    # ---------- 1. 修正后的躯干角 ----------
    print("=" * 86)
    print("1. 躯干倾角 (修正: 站立 ~179 度, 躺平 ~90 度)")
    print("=" * 86)
    by_act = collections.defaultdict(list)
    for r in recs:
        a = torso_angle(r['original_kps'])
        ok = r['label_mask'].all(axis=1)
        for i in range(len(a)):
            if ok[i]:
                by_act[r['action']].append(float(a[i]))
    print("%-22s %6s %10s %10s %10s" % ("动作", "帧数", "中位", "P10", "P90"))
    print("-" * 66)
    for act in sorted(by_act):
        v = np.asarray(by_act[act])
        print("%-22s %6d %10.1f %10.1f %10.1f"
              % (ACTION_CN.get(act, act), len(v), np.median(v),
                 np.percentile(v, 10), np.percentile(v, 90)))

    lie = np.asarray(by_act.get('lie', []))
    oth = np.concatenate([np.asarray(v) for k, v in by_act.items() if k != 'lie'])
    if len(lie):
        print("\n  躺下: 中位 %.1f, IQR [%.1f, %.1f], n=%d"
              % (np.median(lie), np.percentile(lie, 25), np.percentile(lie, 75), len(lie)))
        print("  其余: 中位 %.1f, IQR [%.1f, %.1f], n=%d"
              % (np.median(oth), np.percentile(oth, 25), np.percentile(oth, 75), len(oth)))
        for thr in (100, 120, 140):
            tp = (lie > thr).sum(); fp = (oth > thr).sum()
            print("    阈值 >%d 度: 躺下召回 %.3f | 其余误判 %.3f"
                  % (thr, tp / max(len(lie), 1), fp / max(len(oth), 1)))

    # ---------- 2. 位置混杂 ----------
    print("\n" + "=" * 86)
    print("2. 位置混杂: '位置即动作' 是录制伪影还是真实信号?")
    print("=" * 86)
    Xtr, Atr, POStr, ACtr, STr = build(tr_recs)
    Xte, Ate, POSte, ACte, STe = build(te_recs)
    sc = StandardScaler().fit(Xtr)

    def acc_of(Xtr_, Ytr_, Xte_, Yte_):
        c = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        c.fit(Xtr_, Ytr_)
        return c.score(Xte_, Yte_)

    maj = max(collections.Counter(ACtr).values()) / len(ACtr)
    print("  多数类基线 %.4f" % maj)
    print("  只用 (x,y) 位置        -> %.4f" % acc_of(POStr, ACtr, POSte, ACte))

    # 每个动作的位置中心 -> 位置向量有多少信息
    centers = {}
    for a in set(ACtr):
        centers[a] = POStr[ACtr == a].mean(axis=0)
    print("\n  各动作的位置中心 (Pelvis x,y):")
    for a in sorted(centers):
        v = POStr[ACtr == a]
        print("    %-20s 中心 (%.3f, %.3f)  组内 std %.4f"
              % (ACTION_CN.get(a, a), centers[a][0], centers[a][1],
                 np.linalg.norm(v - centers[a], axis=1).std()))
    print("\n  -> 若各动作位置中心彼此重叠, '位置能预测动作' 就是伪影")

    # 只用**相对姿态**(去位置) 预测动作, 对比
    def rel_feats(recs_):
        """相对姿态特征: 每个关键点减去 Pelvis, 再除以躯干长。"""
        out = []
        for r in recs_:
            k = r['original_kps']
            m = r['label_mask']
            torso = np.linalg.norm(k[:, 2] - k[:, 12], axis=-1)
            for i in range(len(k)):
                if not m[i].any():
                    continue
                v = k[i] - k[i, 8:9]
                out.append((v / max(torso[i], .05)).reshape(-1))
        return np.asarray(out, np.float32)

    # 构造"去位置"的窗口特征: 用相对姿态的窗口统计
    def build_rel(recs_):
        F, ACT = [], []
        for r in recs_:
            ts = r['ts']
            fps = (len(ts) - 1) / float(ts[-1] - ts[0])
            w = max(4, int(round(2.0 * fps)))
            st = max(1, int(round(0.25 * fps)))
            k = r['original_kps']
            torso = np.linalg.norm(k[:, 2] - k[:, 12], axis=-1)
            rel = (k - k[:, 8:9]) / np.maximum(torso, .05)[:, None, None]
            for s in range(0, len(ts) - w + 1, st):
                e = s + w - 1
                if np.diff(ts[s:e + 1]).max() > 0.5:
                    continue
                if not r['label_mask'][e].any():
                    continue
                seg = rel[s:e + 1]
                F.append(np.concatenate([seg.mean(axis=0).reshape(-1),
                                         seg.std(axis=0).reshape(-1)]))
                ACT.append(r['action'])
        return np.asarray(F, np.float32), np.asarray(ACT)

    Ftr_rel, ACtr_rel = build_rel(tr_recs)
    Fte_rel, ACte_rel = build_rel(te_recs)
    print("\n  只用相对姿态(去位置) 预测动作 -> %.4f"
          % acc_of(Ftr_rel, ACtr_rel, Fte_rel, ACte_rel))
    print("  只用 CSI 窗口特征       预测动作 -> %.4f"
          % acc_of(sc.transform(Xtr), ACtr, sc.transform(Xte), ACte))
    # 拼接: CSI + 位置
    print("  CSI + 位置              预测动作 -> %.4f"
          % acc_of(np.hstack([sc.transform(Xtr), POStr]),
                   ACtr, np.hstack([sc.transform(Xte), POSte]), ACte))

    # ---------- 3. CSI 空间自由度 (老师的第二条建议) ----------
    print("\n" + "=" * 86)
    print("3. CSI 的空间分布能否反映人的位置/动作?")
    print("=" * 86)
    # 每条链路的特征 -> 与位置的相关
    print("  各链路(每条 48 tone)的特征与 Pelvis_x / 躯干角的相关:")
    print("    %-8s %-14s %-14s" % ("链路", "vs Pelvis_x", "vs 躯干角"))
    # 用逐帧特征 (非窗口) 求相关
    Fs, ANGs, POSs = [], [], []
    for r in recs:
        k = r['original_kps']
        m = r['label_mask'].all(axis=1)
        seg = r['X']
        mu = seg.mean(axis=0, keepdims=True)
        sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
        sn = (seg - mu) / sd
        for i in range(len(k)):
            if not m[i]:
                continue
            Fs.append(sn[i]); ANGs.append(torso_angle(k[i:i + 1])[0])
            POSs.append(k[i, 8])
    Fs = np.asarray(Fs); ANGs = np.asarray(ANGs); POSs = np.asarray(POSs)
    print("    (逐帧样本 %d, 特征为该帧 zscore 后的幅度)" % len(Fs))
    for link in range(4):
        seg_f = Fs[:, link * 48:(link + 1) * 48]
        # 用该链路的整体水平 (均值) 与位置做相关
        lv = seg_f.mean(axis=1)
        def cc(a, b):
            if a.std() < 1e-12 or b.std() < 1e-12:
                return float('nan')
            return float(np.corrcoef(a, b)[0, 1])
        # 逐 tone 取最大 |r|
        r_x = np.array([cc(seg_f[:, t], POSs[:, 0]) for t in range(48)])
        r_a = np.array([cc(seg_f[:, t], ANGs) for t in range(48)])
        print("    链路%d (idx %3d:%3d)  vs Pelvis_x: max|r| %.3f (tone %d) | "
              "vs 躯干角: max|r| %.3f (tone %d)"
              % (link, link * 48, link * 48 + 47,
                 np.nanmax(np.abs(r_x)), int(np.nanargmax(np.abs(r_x))),
                 np.nanmax(np.abs(r_a)), int(np.nanargmax(np.abs(r_a)))))


if __name__ == "__main__":
    main()
