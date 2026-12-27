"""v4b 与 v6c 模板预测的 val 选权融合 + A 组融合 检查."""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M

RES = r'D:\WiFi-CSI\results'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(r'D:\WiFi-CSI\cv_csi\new_tata')
REF = T.standing_ref_poses(recs); M.REF = REF
a = np.load(RES + r'\setting1_v4b_preds.npz', allow_pickle=True)
b = np.load(RES + r'\setting1_v6c_preds.npz', allow_pickle=True)
assert (a['f_val'] == b['f_val']).all() and (a['e_val'] == b['e_val']).all()
assert (a['f'] == b['f']).all() and (a['e'] == b['e']).all()
print('v4b val %.4f | v6c val %.4f' % (
    M.eval_combined(a['P_val'], a['Y_val'], a['M_val'], a['S_val'], REF)['pck'],
    M.eval_combined(b['P_val'], b['Y_val'], b['M_val'], b['S_val'], REF)['pck']))
best = (-1, 0.0)
for w in np.linspace(0, 1, 11):
    P = (1 - w) * a['P_val'] + w * b['P_val']
    r = M.eval_combined(P, a['Y_val'], a['M_val'], a['S_val'], REF)
    print('  val w=%.1f PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f' % (
        w, r['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3']))
    if r['pck'] > best[0]:
        best = (r['pck'], w)
w = best[1]
print('val 选 w=%.1f' % w)
P = (1 - w) * a['P'] + w * b['P']
r = M.eval_combined(P, a['Y'], a['M'], a['S'], REF)
print('test ens w=%.1f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
    w, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
# 再与 A 组融合
av = np.load(RES + r'\preds_val_A_group.npz', allow_pickle=True)
at = np.load(RES + r'\wiflow_ax210_new_file_boneonly\preds_test.npz', allow_pickle=True)
amap = {(str(av['src'][i]), int(av['frame'][i])): i for i in range(len(av['src']))}
idxv = np.array([amap[(str(ff), int(ee))] for ff, ee in zip(a['f_val'], a['e_val'])])
PAv = av['pred'][idxv].astype('float32')
amap = {(str(at['src'][i]), int(at['frame'][i])): i for i in range(len(at['src']))}
idxt = np.array([amap[(str(ff), int(ee))] for ff, ee in zip(a['f'], a['e'])])
PAt = at['pred'][idxt].astype('float32')
Pv = (1 - w) * a['P_val'] + w * b['P_val']
Pt = P
best2 = (-1, 0.0)
for lam in np.linspace(0, 0.5, 11):
    r = M.eval_combined((1 - lam) * Pv + lam * PAv, a['Y_val'], a['M_val'], a['S_val'], REF)
    if r['pck'] > best2[0]:
        best2 = (r['pck'], lam)
lam = best2[1]
print('val 选 λ=%.2f (PCK %.4f)' % (lam, best2[0]))
r = M.eval_combined((1 - lam) * Pt + lam * PAt, a['Y'], a['M'], a['S'], REF)
print('test ens+A λ=%.2f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
    lam, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
np.savez_compressed(RES + r'\setting1_v4_ens_blend_preds.npz',
                    P=((1 - lam) * Pt + lam * PAt).astype('float32'),
                    P_tpl=Pt.astype('float32'), Y=a['Y'], M=a['M'], S=a['S'],
                    f=a['f'], e=a['e'], lam=lam, w=w)
