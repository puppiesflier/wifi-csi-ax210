import numpy as np

R = r'D:\WiFi-CSI\results'
z = np.load(R + r'\wiflow_ax210_new_file_boneonly\preds_test.npz', allow_pickle=True)
m = z['mask']; act = np.array([str(x) for x in z['action']])
src = np.array([str(x) for x in z['src']])
names = ['Nose', 'Neck', 'RSh', 'RElb', 'RWr', 'LSh', 'LElb', 'LWr', 'MidHip',
         'RHip', 'RKnee', 'RAnk', 'LHip', 'LKnee', 'LAnk']
for fh in sorted(set(src[act == 'lie'])):
    mm = m[src == fh]
    print(fh, 'n=', len(mm), 'avg valid joints/frame', round(float(mm.sum(1).mean()), 2))
    print('  per-joint valid rate:', {names[j]: round(float(mm[:, j].mean()), 2) for j in range(15)})
print('all test avg valid joints/frame', round(float(m.sum(1).mean()), 2))
