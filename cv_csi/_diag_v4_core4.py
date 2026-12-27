import sys, numpy as np
sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
M.ACT_MODE="max"; M.THR=0.2*0.218
recs=T.load_records(r"D:\WiFi-CSI\cv_csi\new_tata")
REF=T.standing_ref_poses(recs)
def hs(k): return np.abs(k[:,11,0]-k[:,0,0])+np.abs(k[:,12,0]-k[:,0,0])
for fac in (0.35,0.4,0.5):
    print("=== factor",fac,"===")
    for a in sorted(set(r["action"] for r in recs)):
        fr=[]; old=[]
        for r in recs:
            if r["action"]!=a: continue
            k=r["kps"]; ref=REF[r["subject"]]
            d=np.linalg.norm(k-ref,axis=-1).max(1)
            if a=="lie":
                cm=(hs(k)>0.25)&(d>0.25)
            elif a=="stand":
                cm=np.zeros(len(d),bool)
            else:
                cm=d>max(M.THR, fac*float(d.max()))
            fr.append(cm.mean()); old.append((d>M.THR).mean())
        print("  %-22s core=%.2f/%.2f  old_active=%.2f/%.2f"%(a,np.min(fr),np.mean(fr),np.min(old),np.mean(old)))
# lie hs>0.25 比例
print("lie hs>0.25 比例:", [round(float((hs([r for r in recs if r["file"]==fn][0]["kps"])>0.25).mean()),2) for fn in ["1lie1.npz","2lie1.npz","2lie2.npz","3lie1.npz"]])
