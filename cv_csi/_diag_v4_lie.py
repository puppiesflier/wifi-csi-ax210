import sys, numpy as np
sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
import train_wiflow_pose_ax210 as T
import exp_setting1_template as M
import exp_setting1_v3 as V3
import exp_setting1_v4 as V4
M.ACT_MODE="max"; M.THR=0.2*0.218
recs=T.load_records(r"D:\WiFi-CSI\cv_csi\new_tata")
REF=T.standing_ref_poses(recs); M.REF=REF
train,val,test=T.split_file_level(recs,seed=42)
trf=set(r["file"] for r in train); vaf=set(r["file"] for r in val)
tpl_old=V3.load_npz_dict(r"D:\WiFi-CSI\results\setting1_v3_tpl_trva.npz")
tpl_new=V4.core_templates_from(train+val,REF)
print("test lie files:", [r["file"] for r in test if r["action"]=="lie"])
def pck(Tp,e,k,mask):
    return T.metric_summary(Tp[None],k[e][None],mask[e][None])["pck20"]
for r in recs:
    if r["action"]!="lie": continue
    sp = "tr" if r["file"] in trf else "va" if r["file"] in vaf else "te"
    k=r["kps"]; ref=REF[r["subject"]]; mk=r["label_mask"]
    cm=V4.core_mask(k,ref,"lie")
    idx=np.arange(4,len(k),5)
    standing=idx[~cm[idx]]; lying=idx[cm[idx]]
    fo=tpl_old.get((r["subject"],"lie"),ref); fn=tpl_new.get((r["subject"],"lie"),ref)
    def group(tpl_p, ids):
        if len(ids)==0: return float("nan")
        return float(np.mean([pck(tpl_p,e,k,mk) for e in ids]))
    fm=k.mean(0)
    print("%-2s %-10s s%d n=%d stan=%d ly=%d | standGrp: REF %.3f filemean %.3f oldTpl %.3f | lyGrp: REF %.3f oldTpl %.3f newTpl %.3f filemean %.3f | all: old %.3f newgate %.3f"%(
        sp,r["file"],r["subject"],len(idx),len(standing),len(lying),
        group(ref,standing),group(fm,standing),group(fo,standing),
        group(ref,lying),group(fo,lying),group(fn,lying),group(fm,lying),
        group(fo,idx),
        float(np.mean([pck(fn if cm[e] else ref,e,k,mk) for e in idx]))))
