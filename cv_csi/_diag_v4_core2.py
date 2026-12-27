"""诊断2: 逐动作 d 分布 / lie 文件时序相位 / 每文件相对阈值选核心帧."""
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
    return np.abs(kps[:, 11, 0] - kps[:, 0, 0]) + np.abs(kps[:, 12, 0] - kps[:, 0, 0])


print('--- 各受试者 REF 与 lie 文件帧样例 ---')
for r in recs:
    if r['action'] == 'lie':
        d = M.joint_dev(r['kps'], REF[r['subject']])
        hs = hspan(r['kps'])
        print('%-8s %-10s n=%3d dmax=%.3f d[50,90,95]=%.3f/%.3f/%.3f hs[50,90,95]=%.2f/%.2f/%.2f  hspan>0.2比例=%.2f' % (
            sp[id(r)], r['file'], len(d), d.max(), *np.quantile(d, [.5, .9, .95]),
            *np.quantile(hs, [.5, .9, .95]), (hs > 0.2).mean()))

r = [x for x in recs if x['file'] == '2lie1.npz'][0]
d = M.joint_dev(r['kps'], REF[2]); hs = hspan(r['kps'])
print('\n2lie1 时序 (每 10 帧): t d hspan nose(x,y) ankleR(x,y)')
for t in range(0, len(d), 10):
    k = r['kps'][t]
    print('%3d %.3f %.2f nose(%+.2f,%+.2f) aR(%+.2f,%+.2f) sh(%+.2f,%+.2f) hp(%+.2f,%+.2f)' % (
        t, d[t], hs[t], k[0, 0], k[0, 1], k[11, 0], k[11, 1], k[1, 0], k[1, 1], k[8, 0], k[8, 1]))
print('\nREF[2] nose', REF[2][0], 'ankleR', REF[2][11], 'sh', REF[2][1], 'hip', REF[2][8])

print('\n--- 各动作逐文件 d 的 q50/q90/max 与阈值选取比例 ---')
for a in sorted(set(r['action'] for r in recs)):
    for r in recs:
        if r['action'] != a or r['subject'] != 2:
            continue
        d = M.joint_dev(r['kps'], REF[r['subject']])
        q50, q90, q95 = np.quantile(d, [.5, .9, .95])
        frac_mid = (d > 0.5 * d.max()).mean()
        frac_1 = (d > max(0.0436, 0.5 * d.max())).mean()
        print('%-8s %-24s d=%.3f/%.3f/%.3f/%.3f frac(>0.5max)=%.2f' % (
            sp[id(r)], r['file'], q50, q90, q95, d.max(), frac_mid))
