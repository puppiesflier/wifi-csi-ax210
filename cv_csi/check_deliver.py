#!/usr/bin/env python3
"""校验交付 npz 与本地 npz 的结构差异，确认能否直接用于训练。"""
import glob
import json
import os
import sys

import numpy as np

DELIV = r"D:\WiFi-CSI\AX210_npz_带相位_交付训练机.tar\AX210_npz_带相位_交付训练机\交付_训练机\npz"
LOCAL = r"D:\WiFi-CSI\cv_csi\cv_csi"


def show(tag, path):
    d = np.load(path, allow_pickle=True)
    files = list(d.files)
    print(f"--- {tag}")
    print("  files:", files)
    for k in files:
        a = d[k]
        if k == "meta":
            continue
        fin = np.isfinite(a).all() if a.dtype.kind == "f" else None
        print(f"  {k:6s} {str(a.shape):16s} {a.dtype}  finite={fin}")
    meta = json.loads(d["meta"].item())
    print("  meta:", json.dumps({k: meta[k] for k in sorted(meta)}, ensure_ascii=False)[:600])
    return d, meta


def main():
    # 交付包
    dfile = sorted(glob.glob(os.path.join(DELIV, "3stand", "*.npz")))[0]
    dd, dmeta = show("交付 3stand", dfile)

    # 本地
    lfile = sorted(glob.glob(os.path.join(LOCAL, "3stand", "*.npz")))[0]
    ld, lmeta = show("本地 3stand", lfile)

    print("\n=== 逐项对比 ===")
    print("帧数 交付/本地:", len(dd["csi"]), len(ld["csi"]))
    if len(dd["csi"]) == len(ld["csi"]):
        a = dd["csi"]
        b = ld["csi"]
        print("csi 幅度 max|diff| =", float(np.abs(a - b).max()))
        print("csi 幅度 完全相同 =", bool(np.array_equal(a, b)))
        print("ts 完全相同 =", bool(np.array_equal(dd["ts"], ld["ts"])))
        print("kps 完全相同 =", bool(np.array_equal(dd["kps"], ld["kps"])))
        print("vis 完全相同 =", bool(np.array_equal(dd["vis"], ld["vis"])))
    print("phase 值域:", float(dd["phase"].min()), float(dd["phase"].max()))
    print("phase 非零比例:", float((dd["phase"] != 0).mean()))

    # 通道排布验证：交付声称 csi = [卡A链0 | 卡A链1 | 卡B链0 | 卡B链1]
    c = dd["csi"].astype(np.float64)
    blocks = c.reshape(len(c), 4, 48)
    print("\n=== 192 维分块相关性（块=链×tone）===")
    bm = blocks.mean(axis=(0, 2))
    print("每块均值:", np.round(bm, 2))
    print("块内 tone 相关均值:")
    for i in range(4):
        v = blocks[:, i, :]
        # 相邻 tone 差分的相关
        dv = np.diff(v, axis=1)
        if dv.std() > 1e-9:
            c1 = np.corrcoef(v[:, :-1].ravel(), v[:, 1:].ravel())[0, 1]
        else:
            c1 = float("nan")
        print(f"  块{i}: tone std={v.std():.3f}  相邻tone相关={c1:.3f}")

    print("\n=== meta 字段对照 ===")
    keys = sorted(set(dmeta) | set(lmeta))
    for k in keys:
        dv = dmeta.get(k, "<无>")
        lv = lmeta.get(k, "<无>")
        flag = "" if dv == lv else "   <-- 不同"
        print(f"  {k:22s} 交付={dv!r:40s} 本地={lv!r:30s}{flag}")


if __name__ == "__main__":
    main()
