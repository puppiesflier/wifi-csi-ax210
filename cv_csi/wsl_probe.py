import glob
import os
import sys

import numpy as np

TOOLS = "/mnt/d/WiFi-CSI/AX210_npz_带相位_交付训练机.tar/AX210_npz_带相位_交付训练机/交付_训练机/tools"
sys.path.insert(0, os.path.join(TOOLS, "vendor"))
from picoscenes import Picoscenes  # noqa: E402

d = "/mnt/d/WiFi-CSI/cv_csi/cv_csi/3stand"
files = sorted(glob.glob(os.path.join(d, "*.csi")))
print("csi 文件:", [os.path.basename(f) for f in files])

fr = Picoscenes(files[0], if_report=False)
raw = fr.raw
print("总 record 数:", len(raw))
n_csi = sum(1 for f in raw if f.get("CSI"))
print("带 CSI 的 record:", n_csi)

r0 = raw[0]
print("record keys:", sorted(r0.keys()))
c = r0["CSI"]
print("CSI keys:", sorted(c.keys()))
print("numTones/numTx/numRx:", c["numTones"], c["numTx"], c["numRx"])
print("Mag shape:", np.asarray(c["Mag"]).shape, "dtype", np.asarray(c["Mag"]).dtype)
print("Phase shape:", np.asarray(c["Phase"]).shape)
print("RxSBasic keys:", sorted(r0["RxSBasic"].keys()))

# 扫前 2000 条，看源 MAC 分布与 time 差
import collections  # noqa: E402

cnt = collections.Counter()
times = []
for f in raw[:3000]:
    cc = f.get("CSI")
    if not cc:
        continue
    a2 = f["StandardHeader"]["Addr2"]
    src = a2 if isinstance(a2, str) else bytes(a2).hex(":")
    cnt[src] += 1
    times.append(int(f["RxSBasic"]["systemns"]))
print("前3000条源分布:", cnt.most_common(5))
t = np.array(times)
print("时间间隔众数(ns):", np.median(np.diff(t)), " 最小:", t.min())

# 是否存在 CFO/SFO
print("CSI 段里的其它字段:", {k: type(v).__name__ for k, v in c.items()})
