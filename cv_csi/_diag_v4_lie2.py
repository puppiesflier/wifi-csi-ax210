import sys, numpy as np
sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
M.ACT_MODE="max"; M.THR=0.2*0.218
recs=T.load_records(r"D:\WiFi-CSI\cv_csi\new_tata")
REF=T.standing_ref_poses(recs)
r=[x for x in recs if x["file"]=="2lie1.npz"][0]
k=r["kps"]; ref=REF[2]
for t in (0,100,215,230,440):
    d=np.linalg.norm(k[t]-ref,axis=-1)
    err=np.linalg.norm(k[t]-ref,axis=-1)
    scale=np.linalg.norm(k[t,2]-k[t,12])
    print("t=%d scale=%.3f thr=%.3f PCKhits=%d/15"%(t,scale,0.2*scale,(err<=0.2*scale).sum()))
    print("  joint err:", np.round(err,3))
    print("  pose:", np.round(k[t],2).tolist())
print("REF:", np.round(ref,2).tolist())
print("SKELETON:", getattr(T,"SKELETON",None), "JOINT_NAMES:", getattr(T,"JOINT_NAMES",None))
