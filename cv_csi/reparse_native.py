#!/usr/bin/env python3
"""用原生帧率(~275fps)重解析 AX210 的 .csi，产出带相位的 npz。

为什么必须自己写而不是用交付包的 reparse_all.py
------------------------------------------------
交付包文档说 `--target-fps 0` 能保留原生帧率，但**代码里不成立**:
reparse_all.reparse_one() 在 `old is not None` 时无条件用旧 npz 的
20fps 网格 (`grid = old["ts"]`) 重采样, target_fps 根本没参与。
即"原生帧率"分支只有"没有旧 npz"时才会走到 —— 而没有旧 npz 的
5 个目录恰好又没有姿态标签。

所以这里自己实现原生帧率路径。

数据链
------
原始 .csi (PicoScenes, 变长 record)
  -> parse_csi_dir(): 目标源筛选 + 两卡按时间戳配对(1ms容差+单调约束)
     -> native 配对流 (3stand: 12963 帧 / 275fps / 47.1s)
  -> 姿态对齐: 旧的 20fps npz 里的 kps 是相机采样(26~60fps)线性插值到
     20fps 网格的结果, 已落盘。原生帧率下的标签只能用它在 native
     时间轴上再插值一次(标注带宽上限仍是 20fps, 见 meta.label_bandwidth)
  -> 保留全部 native 帧, 输出 csi + phase

标签带宽说明(重要)
------------------
相机原始采样(~26~60fps)从未落盘 —— 采集端只在内存里, 采集结束即丢。
磁盘上最细的姿态表示就是 20fps 那张网格。所以原生帧率版 npz 的
kps 是"20fps 网格 -> native 时间轴"的线性插值, **不会凭空多出姿态细节**。
原生帧率真正带来的是 **CSI 采样密度** (275fps vs 20fps): 相位/CFO 这类
快变分量在 20fps 下被混叠掉, 275fps 下才留得住。

自检
----
每个目录重解析后, 用原始算法把 native 降回 20fps 网格, 与旧 npz 的
csi/kps/vis 逐行比对 —— 必须逐位相同, 否则说明重解析口径偏了。
"""
import argparse
import csv
import glob
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

TOOLS = (r"/mnt/d/WiFi-CSI/AX210_交付_训练机(1).tar/"
         r"AX210_交付_训练机(1)/交付_训练机/tools")
SRC_ROOT = "/mnt/d/WiFi-CSI/cv_csi/cv_csi"
OUT_ROOT = "/mnt/d/WiFi-CSI/cv_csi/native_npz"


def _load_collect_mod():
    sys.path.insert(0, os.path.join(TOOLS, "vendor"))
    spec = importlib.util.spec_from_file_location(
        "cv_csi_collect", os.path.join(TOOLS, "cv_csi_collect.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def interp_labels(ots, okps, ovis, tq):
    """把 20fps 网格上的姿态线性插值到 native 时间轴。

    与采集端 interpolate_pose 同语义: 线性插值, 可见度取两端较小。
    """
    n = len(tq)
    kps = np.full((n, okps.shape[1], okps.shape[2]), np.nan, np.float32)
    vis = np.zeros((n, okps.shape[1]), np.float32)
    if len(ots) < 2:
        return kps, vis
    j = np.clip(np.searchsorted(ots, tq, side="right"), 1, len(ots) - 1)
    t0, t1 = ots[j - 1], ots[j]
    a = np.where(t1 > t0, (tq - t0) / np.maximum(t1 - t0, 1e-9), 0.0).astype(np.float32)
    a = np.clip(a, 0.0, 1.0)
    kps = okps[j - 1] + a[:, None, None] * (okps[j] - okps[j - 1])
    vis = np.minimum(ovis[j - 1], ovis[j])
    return kps.astype(np.float32), vis.astype(np.float32)


def resample_to_grid(src_ts, src_val, grid):
    """采集端的取法: idx = clip(searchsorted(ts, grid), 1, len-1)。右邻。"""
    idx = np.clip(np.searchsorted(src_ts, grid), 1, len(src_ts) - 1)
    return src_val[idx]


def reparse_one(src_dir):
    t0 = time.time()
    name = os.path.basename(src_dir.rstrip("/"))
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    try:
        mod = _load_collect_mod()
        csi, pha, ts, rssi, meta = mod.parse_csi_dir(src_dir)
        if csi is None:
            return dict(dir=name, status="FAIL: " + str(meta.get("error")), frames=0)

        # ---- 姿态标签: 来自旧 npz 的 20fps 网格 ----
        olds = sorted(glob.glob(os.path.join(src_dir, "*.npz")))
        old_meta = {}
        pose_ok = False
        okps = ovis = ots = None
        if olds:
            z = np.load(olds[0], allow_pickle=True)
            ots = np.asarray(z["ts"], np.float64)
            okps = np.asarray(z["kps"], np.float32)
            ovis = np.asarray(z["vis"], np.float32)
            try:
                old_meta = json.loads(z["meta"].item())
            except Exception:
                old_meta = {}
            pose_ok = bool(np.isfinite(okps).any() and len(ots) >= 2)

        if pose_ok:
            # 相机覆盖窗口 = 旧 npz 的时间跨度 (npz 的 ts 就是对齐后重采样的网格)
            # 两端各放宽一格 (50ms), 标签用边界保持 (np.interp 语义)
            lo, hi = ots[0] - 0.05, ots[-1] + 0.05
            sel = np.flatnonzero((ts >= lo) & (ts <= hi))
            if len(sel) < 20:
                return dict(dir=name, status="FAIL: native 覆盖窗口内帧数不足",
                            frames=int(len(sel)))
            ts_n = ts[sel]
            csi_n, pha_n, rssi_n = csi[sel], pha[sel], rssi[sel]
            kps_n, vis_n = interp_labels(ots, okps, ovis, ts_n)
        else:
            ts_n, csi_n, pha_n, rssi_n = ts, csi, pha, rssi
            kps_n = np.full((len(ts), okps.shape[1] if okps is not None else 15, 2),
                            np.nan, np.float32)
            vis_n = np.zeros((len(ts), kps_n.shape[1]), np.float32)

        # ---- 自检: 降回 20fps 网格, 与旧 npz 逐行比 ----
        check = "n/a"
        if pose_ok:
            take = np.clip(np.searchsorted(ts_n, ots), 1, len(ts_n) - 1)
            dcsi = float(np.abs(csi_n[take] - np.asarray(
                np.load(olds[0], allow_pickle=True)["csi"], np.float32)).max())
            dz = np.load(olds[0], allow_pickle=True)
            dkps = float(np.abs(kps_n[take] - np.asarray(dz["kps"], np.float32)).max())
            dvis = float(np.abs(vis_n[take] - np.asarray(dz["vis"], np.float32)).max())
            check = "csi %.3g kps %.3g vis %.3g" % (dcsi, dkps, dvis)

        meta.update({
            "fps_native": ((len(ts_n) - 1) / (ts_n[-1] - ts_n[0])) if len(ts_n) > 1 else 0.0,
            "fps_out": ((len(ts_n) - 1) / (ts_n[-1] - ts_n[0])) if len(ts_n) > 1 else 0.0,
            "target_fps": 0,
            "has_phase": True,
            "reparsed": True,
            "pose_source": "reused_interpolated" if pose_ok else "missing",
            "source_dir": name,
            "native_frames_parsed": int(len(ts)),
            "native_frames_kept": int(len(ts_n)),
            "label_bandwidth_hz": 20.0,
            "label_source": "20fps npz grid -> native timeline (linear interp)",
            "roundtrip_check": check,
            "camera_source": old_meta.get("camera_source"),
            "clock_skew_ms": old_meta.get("clock_skew_ms"),
            "clock_offset": old_meta.get("clock_offset"),
        })
        meta.pop("dropped_frames", None)

        fn = "cv_%s_native_%s.npz" % (name, time.strftime("%Y%m%d_%H%M%S"))
        path = os.path.join(out_dir, fn)
        np.savez_compressed(path, csi=csi_n.astype(np.float32),
                            phase=pha_n.astype(np.float32),
                            ts=ts_n.astype(np.float64),
                            kps=kps_n, vis=vis_n, rssi=rssi_n.astype(np.int16),
                            meta=np.array([json.dumps(meta, ensure_ascii=False)]))
        return dict(dir=name, status="OK", frames=int(len(ts_n)),
                    fps=meta["fps_native"], check=check,
                    secs=round(time.time() - t0, 1))
    except Exception as e:
        return dict(dir=name, status="EXC %s: %s" % (type(e).__name__, e), frames=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT_ROOT, exist_ok=True)
    dirs = sorted(d for d in glob.glob(os.path.join(SRC_ROOT, "*"))
                  if os.path.isdir(d) and glob.glob(os.path.join(d, "*.csi")))
    if a.limit:
        dirs = dirs[:a.limit]
    print("待处理 %d 个目录, workers=%d -> %s" % (len(dirs), a.workers, OUT_ROOT),
          flush=True)
    t0 = time.time()
    rows = []
    with mp.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(reparse_one, dirs), 1):
            rows.append(r)
            print("[%2d/%d] %-24s %-28s %6s 帧  fps=%s  %s"
                  % (i, len(dirs), r["dir"], r["status"], r.get("frames", 0),
                     ("%.1f" % r["fps"]) if r.get("fps") else "-",
                     r.get("check", "")), flush=True)
    with open(os.path.join(OUT_ROOT, "_reparse_summary.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dir", "status", "frames", "fps", "check", "secs"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in
                        ["dir", "status", "frames", "fps", "check", "secs"]})
    print("\n总耗时 %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
