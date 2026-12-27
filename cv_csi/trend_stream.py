"""姿态变化趋势 —— 流式推理 (模拟实时) + HTML 演示数据导出。

模拟真实部署的时序
------------------
真实场景是"一帧一帧来"的, 所以这里用**环形缓冲区**逐帧推进:
    每来一帧 -> 推入缓冲区 -> 满了就出一个判定 -> 弹出最老的一帧
不是"等整个文件读完了再滑窗", 所以每条输出的时间戳 = 该时刻**已经**能给出的结论。
这就是部署时真实的行为 (含窗口延迟)。

三条输出通道
------------
    1. 在动判定   model_move.pkl  -> "此刻人是否在动" (帧级 F1 0.805)
    2. 动作标签   model_action.pkl -> "在做哪个动作"     (准确率 53.4%)
    3. 强度曲线   免训练, |dCSI| 的滑动均值 -> "动得多剧烈" (时序相关 r 0.349)
三者叠加在同一条时间轴上 = 姿态变化趋势。

用法
----
    python trend_stream.py --npz <文件> --out demo.json
    python trend_stream.py --npz-dir D:\\...\\tata\\stand --out demo.json
"""
import argparse
import collections
import json
import os
import os.path as osp
import pickle
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

CN = {"bend": "弯腰", "both_lift": "抬双手", "front_walk": "前后走",
      "left_and_right_walk": "左右走", "hand_lift": "单手抬起", "turn": "转身",
      "lie": "躺下", "sit": "坐下", "squat": "蹲下站起", "stand": "静止"}


# ----------------------------------------------------------------------
def window_features(seg, mode="rich"):
    """与训练严格一致。seg: (T,192) log1p 幅值。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(0)
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


def load_blob(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def blob_win(blob, default=3.0):
    """窗口长度: 两个脚本的键名不同 (win_sec / window_sec), 兼容读取。"""
    return float(blob.get("win_sec", blob.get("window_sec", default)))


def blob_stride(blob, default=8):
    return int(blob.get("stride_div", default))


def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


# ----------------------------------------------------------------------
def stream_npz(path, move_blob, action_blob, target_fps=20.0,
               move_smooth=3, min_action_conf=.30):
    """逐帧推进的流式推理。返回时间轴上的三条通道。"""
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], np.float64)
    ts = np.asarray(z["ts"], np.float64)
    if csi.shape[1] != 192:
        raise ValueError("需要 192 维, 实际 %s" % (csi.shape,))
    log = np.log1p(np.maximum(csi, 0))

    # 重采样到 20fps (与训练一致)
    dur = float(ts[-1] - ts[0])
    cur = (len(ts) - 1) / dur
    if abs(cur - target_fps) / target_fps > .02:
        grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / target_fps)
        idx = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
        lo, hi = ts[idx - 1], ts[idx]
        w = ((grid - lo) / np.maximum(hi - lo, 1e-9)).reshape((-1, 1))
        log = log[idx - 1] * (1 - w) + log[idx] * w
        ts = grid

    n = len(log)
    fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
    t0 = ts[0]

    # ---- 通道3: 强度曲线 (免训练) ----
    energy = np.zeros(n)
    if n > 1:
        energy[1:] = np.abs(np.diff(log, axis=0)).mean(axis=1)
    energy = smooth(energy, 5)
    e_lo, e_hi = float(np.percentile(energy, 5)), float(np.percentile(energy, 95))
    e_rng = max(e_hi - e_lo, 1e-9)
    energy_n = np.clip((energy - e_lo) / e_rng, 0, 1)

    # ---- 通道1: 在动检测 (环形缓冲区) ----
    mv_win = int(round(blob_win(move_blob, 0.5) * fps))
    mv_st = max(1, mv_win // blob_stride(move_blob, 2))
    mv_ens = move_blob["ensemble"]
    mv_idx1 = list(mv_ens.classes_).index(1)

    # ---- 通道2: 动作分类 (环形缓冲区) ----
    ac_win = int(round(blob_win(action_blob, 3.0) * fps))
    ac_st = max(1, ac_win // blob_stride(action_blob, 8))
    ac_ens = action_blob["ensemble"]
    ac_cls = list(ac_ens.classes_)

    # 帧级结果 (逐帧)
    mv_prob = np.zeros(n)
    mv_pred = np.zeros(n, int)
    ac_prob = np.zeros(n)
    ac_lab = np.array([""] * n, dtype=object)
    ac_conf = np.zeros(n)

    # 环形缓冲区: 分别维护两个窗口
    buf_mv = []
    buf_ac = []
    next_mv = mv_win
    next_ac = ac_win

    for i in range(n):
        buf_mv.append(log[i])
        if len(buf_mv) > mv_win:
            buf_mv.pop(0)
        buf_ac.append(log[i])
        if len(buf_ac) > ac_win:
            buf_ac.pop(0)

        if len(buf_mv) == mv_win and i >= next_mv - 1:
            f = window_features(np.asarray(buf_mv))[None, :]
            p = mv_ens.predict_proba(f)[0, mv_idx1]
            mv_prob[i] = p
            mv_pred[i] = 1 if p >= .5 else 0
            next_mv += mv_st

        if len(buf_ac) == ac_win and i >= next_ac - 1:
            f = window_features(np.asarray(buf_ac))[None, :]
            pr = ac_ens.predict_proba(f)[0]
            j = int(np.argmax(pr))
            ac_prob[i] = pr[j]
            ac_lab[i] = ac_cls[j]
            ac_conf[i] = pr[j]
            next_ac += ac_st

    # 时间平滑: 多数票 (抑制单窗口抖动)
    def majority(flags, k):
        if k <= 1 or len(flags) < 3:
            return flags
        out = flags.copy()
        for i in range(len(flags)):
            lo = max(0, i - k // 2)
            hi = min(len(flags), lo + k)
            lo = max(0, hi - k)
            seg = flags[lo:hi]
            out[i] = 1 if seg.mean() >= .5 else 0
        return out

    mv_pred_s = majority(mv_pred, move_smooth)

    # 动作标签平滑: 众数 + 只保留高置信度
    ac_lab_s = np.array([""] * n, dtype=object)
    ac_conf_s = np.zeros(n)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, lo + 5)
        lo = max(0, hi - 5)
        cnt = collections.Counter([x for x in ac_lab[lo:hi] if x])
        if not cnt:
            continue
        best, bk = cnt.most_common(1)[0]
        if bk >= 2 or (i >= ac_win and ac_conf[i] >= min_action_conf):
            ac_lab_s[i] = best
            # 该窗口内该标签的平均置信度
            cs = [ac_conf[j] for j in range(lo, hi) if ac_lab[j] == best]
            ac_conf_s[i] = float(np.mean(cs)) if cs else 0.0

    # 真值 (仅用于对照展示, 部署时没有)
    truth = None
    if "kps" in z.files:
        kps = np.asarray(z["kps"], np.float64)
        vis = np.asarray(z["vis"], np.float64)
        m = min(len(kps), len(vis))
        step = np.linalg.norm(np.diff(kps[:m].astype(np.float64), axis=0), axis=-1)
        adj = (vis[1:m] >= .5) & (vis[:m - 1] >= .5)
        torso = np.maximum(np.linalg.norm(kps[:m, 2] - kps[:m, 12], axis=-1), 1e-6)
        mo = (np.sum(np.where(adj, step, 0), axis=1)
              / np.maximum(adj.sum(axis=1), 1)) / torso[1:]
        mo = smooth(mo, 5)
        # 真值与帧对齐: mo[i] 对应 ts[i+1], 往前补一位并截断到 n
        mo = np.concatenate([[mo[0]] if len(mo) else [0.0], mo])[:n]
        if len(mo) < n:
            mo = np.pad(mo, (0, n - len(mo)))
        truth = dict(motion=mo.tolist(),
                     move=(mo > 0.015).astype(int).tolist())

    return dict(
        file=osp.basename(path),
        dir=osp.basename(osp.dirname(path)),
        fps=float(fps),
        n=n,
        dur=float(ts[-1] - t0),
        t=(ts - t0).tolist(),
        move_pred=mv_pred_s.tolist(),
        move_prob=[round(float(v), 4) for v in mv_prob],
        action=[CN.get(x, x) if x else "" for x in ac_lab_s],
        action_id=[str(x) for x in ac_lab_s],
        action_conf=[round(float(v), 4) for v in ac_conf_s],
        energy=[round(float(v), 4) for v in energy_n],
        truth=truth,
    )


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", default=[])
    ap.add_argument("--npz-dir", default="")
    ap.add_argument("--model-dir", default=r"D:\WiFi-CSI\results\trend_demo")
    ap.add_argument("--out", default=r"D:\WiFi-CSI\results\trend_demo\demo_data.json")
    ap.add_argument("--target-fps", type=float, default=20.0)
    args = ap.parse_args()

    move_blob = load_blob(osp.join(args.model_dir, "model_move.pkl"))
    action_blob = load_blob(osp.join(args.model_dir, "model_action.pkl"))
    print("在动检测器: 窗口 %.1fs stride=1/%d | 动作分类器: 窗口 %.1fs stride=1/%d"
          % (blob_win(move_blob, .5), blob_stride(move_blob, 2),
             blob_win(action_blob, 3.), blob_stride(action_blob, 8)))

    files = list(args.npz)
    if args.npz_dir:
        for root, _, names in os.walk(args.npz_dir):
            for fn in sorted(names):
                if fn.endswith(".npz"):
                    files.append(osp.join(root, fn))

    out = []
    for p in files:
        try:
            r = stream_npz(p, move_blob, action_blob, args.target_fps)
        except Exception as e:
            print("  %s 跳过: %s" % (osp.basename(p), e))
            continue
        # 统计: 与真值对比 (真值运动量比帧数少 1, 取前 n-1 帧对齐)
        acc_txt = ""
        if r["truth"]:
            mp = np.array(r["move_pred"], int)[:len(r["truth"]["move"])]
            tm = np.array(r["truth"]["move"], int)[:len(mp)]
            acc = float((mp == tm).mean()) if len(tm) else 0.0
            acc_txt = "  在动判定帧级吻合 %.1f%%" % (acc * 100)
        print("  %-24s %5.1fs %4d 帧%s"
              % (r["file"], r["dur"], r["n"], acc_txt))
        out.append(r)

    os.makedirs(osp.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(files=out), f, ensure_ascii=False)
    print("\n-> %s (%d 个文件)" % (args.out, len(out)))


if __name__ == "__main__":
    main()
