import sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, r"D:\WiFi-CSI\cv_csi")
import train_wiflow_pose_ax210 as T
recs=T.load_records(r"D:\WiFi-CSI\cv_csi\new_tata")
lens=[len(r["ts"]) for r in recs]
print("min/max/median len", min(lens), max(lens), int(np.median(lens)))
torch.set_num_threads(8)
class Net(nn.Module):
    def __init__(self, ci=192, h=64, nc=11):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(ci,h,5,padding=2), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(h,h,3,padding=2,dilation=2), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(h,h,3,padding=4,dilation=4), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h,h,3,padding=8,dilation=8), nn.BatchNorm1d(h), nn.ReLU())
        self.ha=nn.Linear(h,1); self.hc=nn.Linear(h,nc)
    def forward(self,x):
        z=self.net(x)
        return self.ha(z.transpose(1,2)).squeeze(-1), self.hc(z.transpose(1,2))
net=Net()
opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
x=torch.randn(16,192,96)
t=time.time()
for i in range(10):
    la,lc=net(x)
    loss=la.mean()+lc.mean(); opt.zero_grad(); loss.backward(); opt.step()
print("10 steps batch16 L96: %.2fs -> per step %.3fs"%(time.time()-t,(time.time()-t)/10))
