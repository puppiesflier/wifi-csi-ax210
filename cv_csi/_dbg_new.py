import sys
import numpy as np
sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_test_session_reg as R
import realtime_posture_change_energy as RT

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
new_recs = T.load_records(NEW)
REF = T.standing_ref_poses(new_recs)
I = RT.prep(new_recs, REF)

for it in I[:5]:
    e_s, thr, pred = RT.detect_file(it, 20.0, 0.25)
    ts = it['ts'] - it['ts'][0]
    print(it['file'], 'dur %.1f' % ts[-1], 'gt core %.2f' % (it['dev_s'] > 0.03).mean(),
          'e_s max %.3f thr med %.3f' % (np.nanmax(e_s), np.nanmedian(thr)),
          'pred frac %.2f' % pred.mean())
    for a, b in RT.SW.segs(it['dev_s'] > 0.03, it['ts'], 0.5, 1.0):
        print('   GT seg', round(a, 1), round(b, 1))
    for a, b in RT.SW.segs(pred, it['ts'], 0.5, 1.0):
        print('   pred seg', round(a, 1), round(b, 1))
