"""直接反查官方窗口的帧格点: 每个窗口的每一列在全文件里最匹配哪一列。

做法: 把前 N 个窗口摊平成 (N*20, 540) 的矩阵 M, 对每个查询列求最近邻,
输出 (窗口号, 列号) -> (匹配窗口号, 匹配列号), 从而还原真实的帧索引结构。
"""
import os
import numpy as np

D = r"D:\WiFi-CSI\archive\preprocessed_csi_data"
csi = np.load(os.path.join(D, "csi_windows.npy"), mmap_mode="r")
win = np.load(os.path.join(D, "window_info.npz"))
w2f = win["window_to_file"]
w2fr = win["window_to_frame"]

N = 120
idx = np.where(w2f == 0)[0][:N]
W = np.asarray(csi[idx]).reshape(-1, 540)          # (N*20, 540)
W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)

q = W.copy()
sim = q @ W.T                                    # (N*20, N*20) 余弦相似度
np.fill_diagonal(sim, -2)

print("查询(窗口,列) -> 最佳匹配(窗口,列)   [窗口内列差 = 帧偏移]")
for wi in [0, 1, 2, 3, 5, 10, 20, 40, 60, 80, 100, 119]:
    for ci in [0, 1, 9, 18, 19]:
        qi = wi * 20 + ci
        j = int(np.argmax(sim[qi]))
        mw, mc = divmod(j, 20)
        print(f"  w{wi:>3}c{ci:>2}  ->  w{mw:>3}c{mc:>2}   帧差(列)={mc - ci:+3d}  "
              f"窗口差={mw - wi:+4d}  sim={sim[qi, j]:.4f}")

# 反向: 匹配窗口 j 的第 0 列, 它对应哪些查询
print("\n反查: 每个查询列的最近邻的列偏移分布 (以窗口内偏移计)")
offs = []
for qi in range(len(W)):
    j = int(np.argmax(sim[qi]))
    mw, mc = divmod(j, 20)
    qw, qc = divmod(qi, 20)
    offs.append(mc - qc)
offs = np.array(offs)
vals, cnts = np.unique(offs, return_counts=True)
for v, n in sorted(zip(vals, cnts), key=lambda x: -x[1])[:10]:
    print(f"  列偏移 {v:+3d} : {n} 次")
