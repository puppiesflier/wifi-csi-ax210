import sys, numpy as np
sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
recs = T.load_records(r"D:\WiFi-CSI\cv_csi\new_tata")
REF = T.standing_ref_poses(recs)
for fn in ("2lie1.npz","2stand_1.npz","1lie1.npz"):
    r=[x for x in recs if x["file"]==fn][0]
    k=r["kps"]; ref=REF[r["subject"]]
    d=np.linalg.norm(k-ref,axis=-1)
    print(fn, "per-joint dev median:", np.round(np.median(d,0),3))
    print("   max-joint median:", np.round(np.median(d,0).max(),3), "frame d mean:", np.round(d.max(1).mean(),3))
    if fn=="2lie1.npz":
        # lying phase frames 200-250
        dl=d[200:250]
        print("   lying per-joint dev:", np.round(np.median(dl,0),3), "dmax med", np.round(np.median(dl.max(1)),3))
        print("   lying pose mean nose/ankleR/sh/hip:", np.round(k[200:250].mean(0)[[0,11,1,8]],3))
