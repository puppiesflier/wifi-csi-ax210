"""用 v4b 的 val 最优配置输出 val/test 预测 (含逐受试者), 供融合使用."""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v4b as V4B           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
recs = T.load_records(NEW)
REF = T.standing_ref_poses(recs); M.REF = REF
train, val, test = T.split_file_level(recs, seed=42)
rmap = {r['file']: r for r in recs}
cfg = dict(agg='pa_weight', k=21, thr=0.7, tau=0.30, rest='lie_only', soft=False)
tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
D_val = V3.load_probs(osp.join(RES, 'setting1_v4_val_probs.npz'))
D_te = V3.load_probs(osp.join(RES, 'setting1_v4_test_probs.npz'))
PC_val = {cfg['k']: V4B.precompute(D_val, tpl_val, rest_val, cfg['k'])}
PC_te = {cfg['k']: V4B.precompute(D_te, tpl_te, rest_te, cfg['k'])}
r_v, P_v, s5v, Yv, Mv, fv, ev, sv, yv, fnv, actv_ = V4B.decode_b(
    D_val, PC_val[cfg['k']], tpl_val, rest_val, rmap, REF, cfg)
r_t, P_t, s5t, Yt, Mt, ft, et, st, yt, fnt, actt = V4B.decode_b(
    D_te, PC_te[cfg['k']], tpl_te, rest_te, rmap, REF, cfg)
print('val', {k: round(v, 4) for k, v in r_v.items() if isinstance(v, float)})
print('test', {k: round(v, 4) for k, v in r_t.items() if isinstance(v, float)})
np.savez_compressed(osp.join(RES, 'setting1_v4b_preds.npz'),
                    P_val=P_v[s5v], Y_val=Yv[s5v], M_val=Mv[s5v], S_val=sv[s5v],
                    f_val=fv[s5v], e_val=ev[s5v],
                    P=P_t[s5t], Y=Yt[s5t], M=Mt[s5t], S=st[s5t],
                    f=ft[s5t], e=et[s5t], y=yt[s5t], file_pred=fnt[s5t],
                    active=actt[s5t].astype(int), cfg=str(cfg))
