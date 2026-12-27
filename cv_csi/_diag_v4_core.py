"""诊断: 各动作文件的姿态核心帧 (远离站姿/水平度) 分布, 为 v4 核心帧活跃标签+模板设计."""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402
import exp_setting1_template as M     # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(NEW)
REF = T.standing_ref_poses(recs)
train, val, test = T.split_file_level(recs, seed=42)
trf = set(r['file'] for r in train); vaf = set(r['file'] for r in val); tef = set(r['file'] for r in test)
sp = {id(r): ('tr' if r['file'] in trf else 'va' if r['file'] in vaf else 'te') for r in recs}


def hspan(kps):
    """水平跨度: 脚踝到鼻子的水平距离和 (躺姿大)."""
    return np.abs(kps[:, 11, 0] - kps[:, 0, 0]) + np.abs(kps[:, 12, 0] - kps[:, 0, 0])


def vert_span(kps):
    """躯干垂直度: |髋中点y - 肩中点y| (站立大, 躺下小)."""
    sh = (kps[:, 1, 1] + kps[:, 5, 1]) / 2
    hp = (kps[:, 8, 1] + kps[:, 12, 1]) / 2
    return np.abs(sh - hp)


def geom_ar(kps, mask):
    out = np.full(len(kps), np.nan)
    for t in range(len(kps)):
        _, _, ar, nc = T.frame_geometry(kps[t], mask[t])
        out[t] = ar
    return out


for r in recs:
    if r['subject'] != 2:
        continue
    if not (r['action'] in ('lie', 'squat') or r['action'] == 'stand'):
        continue
    d = M.joint_dev(r['kps'], REF[r['subject']])
    af = M.active_flag(r['kps'], REF[r['subject']])
    ar = geom_ar(r['kps'], r['label_mask'])
    hs = hspan(r['kps'])
    vs = vert_span(r['kps'])
    print('%-8s %-24s n=%3d act=%.2f d[q10,50,90]=%.3f/%.3f/%.3f hspan[50,90]=%.2f/%.2f vs[50,10]=%.2f/%.2f ar[50,10]=%.2f/%.2f' % (
        sp[id(r)], r['file'], len(d), af.mean(),
        np.quantile(d, .1), np.median(d), np.quantile(d, .9),
        np.median(hs), np.quantile(hs, .9), np.median(vs), np.quantile(vs, .1),
        np.nanmedian(ar), np.nanquantile(ar, .1)))

print('\n--- 所有文件: 每动作 active率 / 核心比例(d > 0.5*max_d) ---')
for a in sorted(set(r['action'] for r in recs)):
    rows = []
    for r in recs:
        if r['action'] != a:
            continue
        d = M.joint_dev(r['kps'], REF[r['subject']])
        af = M.active_flag(r['kps'], REF[r['subject']])
        core = d > max(0.15, 0.5 * d.max())   # 试阈值
        rows.append((af.mean(), core.mean()))
    if rows:
        arr = np.array(rows)
        print('%-22s files=%2d active=%.2f/%.2f core=%.2f/%.2f' % (
            a, len(rows), arr[:, 0].min(), arr[:, 0].mean(), arr[:, 1].min(), arr[:, 1].mean()))
