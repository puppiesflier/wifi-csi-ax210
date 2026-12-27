import sys
import numpy as np
sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
import exp_test_session_reg as R

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
TATA = r'D:\WiFi-CSI\cv_csi\tata'


def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode='same')


def stats(recs, REF, tag):
    dev_all, spd_all = [], []
    for r in recs[:30]:
        ts = r['ts']; kps = r['kps']; vis = r['vis']
        n = len(ts); fps = (n - 1) / max(float(ts[-1] - ts[0]), 1e-9)
        k = max(3, int(round(1.0 * fps)) | 1)
        ref = REF[r['subject']]
        d = np.linalg.norm(kps - ref[None], axis=-1)
        m = vis >= 0.5
        dev = np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)
        step = np.linalg.norm(np.diff(kps, axis=0, prepend=kps[:1]), axis=-1)
        spd = np.where(m, step, 0).sum(1) / np.maximum(m.sum(1), 1)
        dev_all.append(smooth(dev, k)); spd_all.append(smooth(spd, k))
    dv = np.concatenate(dev_all); sp = np.concatenate(spd_all)
    print(tag, 'dev p10/50/80/90/95/99:', np.round(np.percentile(dv, [10, 50, 80, 90, 95, 99]), 4))
    print(tag, 'spd p10/50/80/90/95/99:', np.round(np.percentile(sp, [10, 50, 80, 90, 95, 99]), 4))
    for th in (0.02, 0.03, 0.04, 0.05):
        print(tag, 'dev>%.2f frac: %.3f' % (th, (dv > th).mean()))


new_recs = T.load_records(NEW)
REF = T.standing_ref_poses(new_recs)
tata_recs = T.load_records(TATA)
test_recs = R.load_new_records()
stats(new_recs, REF, 'new_tata')
stats(tata_recs, REF, 'tata')
stats(test_recs, REF, 'tonight')
