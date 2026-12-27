"""AX210 动作分类 —— 离线推理 (对新的 npz 采集文件做滑窗预测)。

用法
----
    # 单个文件, 打印逐窗口结果
    python action_infer_ax210.py --npz D:\\path\\to\\cv_20261215_101112.npz

    # 整个目录
    python action_infer_ax210.py --npz-dir D:\\path\\to\\dir --out preds.csv

    # 实时流式 (从串口/UDP 喂 CSI 帧)
    python action_infer_ax210.py --stream --port COM3

模型
----
    results/action_cls_final/model.pkl 里是 5 个种子 RandomForest 的投票集成。
    特征提取与训练脚本 train_action_final.py 严格一致 (window_features)。

注意
----
    * 推理时**不需要**姿态标签 (kps/vis), 只要 csi 和 ts。
    * 窗口 3.0 秒, 所以前 3 秒没有输出。
    * 若输入的 fps 与训练时 (20fps) 不同, 需要重采样, 见 --target-fps。
"""
import argparse
import collections
import os
import os.path as osp
import pickle
import sys
import time

import numpy as np

DEFAULT_MODEL = r"D:\WiFi-CSI\results\action_cls_final\model.pkl"


def window_features(seg, mode="rich"):
    """与训练完全一致的特征提取。seg: (T,192) log1p 幅值。"""
    mu = seg.mean(axis=0, keepdims=True)
    sd = np.maximum(seg.std(axis=0, keepdims=True), .01)
    sn = (seg - mu) / sd
    if mode == "diff":
        return np.abs(np.diff(sn, axis=0)).mean(0)
    if mode == "both":
        return np.concatenate([sn.mean(0), sn.std(0),
                               np.abs(np.diff(sn, axis=0)).mean(0)])
    d1 = np.diff(sn, axis=0)
    d2 = np.diff(sn, n=2, axis=0) if len(sn) > 2 else d1
    return np.concatenate([
        sn.mean(0), sn.std(0),
        np.abs(d1).mean(0), d1.std(0),
        np.abs(d2).mean(0),
        np.percentile(sn, 90, axis=0) - np.percentile(sn, 10, axis=0),
    ])


def load_model(path=DEFAULT_MODEL):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    return blob


def resample_to_fps(log, ts, target_fps):
    """把 CSI 序列重采样到目标帧率 (最近邻, 与采集端 cv_collect.py 口径一致)。

    训练数据是 20fps 均匀的。输入若不是 20fps, 不重采样会让窗口的物理
    跨度偏离 3 秒, 特征分布就错位了。
    """
    if target_fps <= 0:
        return log, ts
    dur = float(ts[-1] - ts[0])
    if dur <= 0:
        return log, ts
    cur_fps = (len(ts) - 1) / dur
    if abs(cur_fps - target_fps) / target_fps < 0.02:
        return log, ts
    grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / target_fps)
    idx = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    lo, hi = ts[idx - 1], ts[idx]
    w = ((grid - lo) / np.maximum(hi - lo, 1e-9)).reshape((-1, 1))
    out = log[idx - 1] * (1 - w) + log[idx] * w
    return out, grid


def predict_npz(path, blob, target_fps=20.0, stride_div=None, smooth=3):
    """对单个 npz 做滑窗预测, 返回逐窗口结果。"""
    z = np.load(path, allow_pickle=True)
    csi = np.asarray(z["csi"], dtype=np.float64)
    ts = np.asarray(z["ts"], dtype=np.float64)
    if "csi" not in z.files or csi.shape[1] != 192:
        raise ValueError("需要 csi 字段且维度为 192, 实际 %s" % (csi.shape,))
    log = np.log1p(np.maximum(csi, 0))
    log, ts = resample_to_fps(log, ts, target_fps)
    n = len(log)
    fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)

    win_sec = blob.get('window_sec', 3.0)
    div = stride_div or blob.get('stride_div', 8)
    mode = blob.get('feature', 'rich')
    w = max(4, int(round(win_sec * fps)))
    st = max(1, w // div)

    ens = blob['ensemble']
    classes = blob['classes']
    cn = blob.get('action_cn', {})

    rows = []
    buf = []
    for i in range(n):
        buf.append(log[i])
        if len(buf) > w:
            buf.pop(0)
        if len(buf) < w:
            continue
        f = window_features(np.asarray(buf), mode)[None, :]
        pred = ens.predict(f)[0]
        t_end = float(ts[i] - ts[0])
        rows.append(dict(window_end_sec=t_end, pred=pred, pred_cn=cn.get(pred, pred)))

    # 时间平滑 (多数票), 抑制单窗口抖动
    if smooth > 1 and len(rows) > 1:
        smoothed = []
        for i in range(len(rows)):
            lo = max(0, i - smooth // 2)
            hi = min(len(rows), lo + smooth)
            lo = max(0, hi - smooth)
            cnt = collections.Counter(r['pred'] for r in rows[lo:hi])
            best = cnt.most_common(1)[0][0]
            smoothed.append(dict(rows[i], pred=best, pred_cn=cn.get(best, best),
                                 raw_pred=rows[i]['pred']))
        rows = smoothed
    return rows, fps, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', action='append', default=[])
    ap.add_argument('--npz-dir', default='')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--target-fps', type=float, default=20.0)
    ap.add_argument('--smooth', type=int, default=3)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    blob = load_model(args.model)
    cn = blob.get('action_cn', {})
    print("模型: %s" % args.model)
    print("窗口 %.1fs | 特征 %s | %d 类 | 种子 %d"
          % (blob.get('window_sec', 3.0), blob.get('feature', 'rich'),
             len(blob['classes']), len(blob.get('seeds', []))))

    files = list(args.npz)
    if args.npz_dir:
        for root, _, names in os.walk(args.npz_dir):
            for fn in sorted(names):
                if fn.endswith('.npz'):
                    files.append(osp.join(root, fn))

    out_rows = []
    for path in files:
        try:
            rows, fps, w = predict_npz(path, blob, args.target_fps, smooth=args.smooth)
        except Exception as e:
            print("  %s  跳过: %s" % (osp.basename(path), e))
            continue
        name = osp.basename(path)
        print("\n=== %s (%.1f fps, 窗口 %d 帧, %d 个窗口) ==="
              % (name, fps, w, len(rows)))
        cnt = collections.Counter(r['pred'] for r in rows)
        for r in rows[::max(1, len(rows) // 12)]:
            print("   t=%6.2fs  %s" % (r['window_end_sec'], r['pred_cn']))
        print("   分布: %s"
              % ", ".join("%s %d" % (cn.get(k, k), v)
                          for k, v in cnt.most_common()))
        for r in rows:
            out_rows.append(dict(source_file=name, window_end_sec=round(r['window_end_sec'], 3),
                                 pred=r['pred'], pred_cn=r['pred_cn']))

    if args.out and out_rows:
        import csv
        with open(args.out, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['source_file', 'window_end_sec', 'pred', 'pred_cn'])
            w.writeheader(); w.writerows(out_rows)
        print("\n预测明细 -> %s (%d 行)" % (args.out, len(out_rows)))


if __name__ == '__main__':
    main()
