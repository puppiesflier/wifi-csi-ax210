"""验证用户观察: E2-B 视频里"所有动作的预测动的都是同一套模式"。

做法: 对受试者3 每个动作, 求 (预测 - 自校准原点) 的平均偏离向量 (30维),
      然后算 动作 x 动作 的余弦相似度矩阵:
      - 若预测侧非对角元都很高 (比如 >0.7) => 所有动作共享一套"动法" (假动作分量)
      - 真值侧同样算一遍作对照 (真值各动作方向应该彼此很不同)
"""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
CK = [r'D:\WiFi-CSI\results\wiflow_ax210_new_e2_delta',
      r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff']


def mean_dev(m, subj, act, which='pred'):
    """各动作的平均偏离向量 (相对自校准原点 / 真值站立参考)。"""
    src = m['pred'] if which == 'pred' else m['Y']
    cal = T.self_calib_ref(m['pred'], subj, act)          # 原点=模型stand输出均值
    ref = T.standing_ref_poses(T.load_records(NEW))       # 真值站立参考
    origin = {s: (cal[int(s)] if which == 'pred' else ref[int(s)]) for s in set(subj.tolist())}
    org = np.stack([origin[int(s)] for s in subj])
    d = (src - org).reshape(len(src), -1)
    out = {}
    for a in sorted(set(act.tolist())):
        i = act == a
        if a == 'stand' or i.sum() == 0:
            continue
        v = d[i].mean(0)
        out[a] = v / max(np.linalg.norm(v), 1e-12)
    return out


def cosmat(u, v=None):
    ks = sorted(u)
    A = np.stack([u[k] for k in ks])
    B = np.stack([v[k] for k in ks]) if v is not None else A
    M = A @ B.T
    return ks, M


for ck in CK:
    m = np.load(ck + r'\preds_test.npz', allow_pickle=True)
    pred, act, subj = m['pred'], m['action'], m['subject']
    mm = dict(pred=pred, Y=m['Y'])
    up = mean_dev(mm, subj, act, 'pred')
    uy = mean_dev(mm, subj, act, 'Y')
    ks, Mp = cosmat(up)
    _, My = cosmat(uy)
    off = Mp[~np.eye(len(ks), dtype=bool)]
    print('=' * 96)
    print(ck.rsplit('\\', 1)[-1])
    print('  预测侧 动作间方向余弦: 均值 %.3f  中位 %.3f  最大 %.3f' %
          (off.mean(), np.median(off), off.max()))
    print('  真值侧 动作间方向余弦: 均值 %.3f  中位 %.3f' %
          (My[~np.eye(len(ks), dtype=bool)].mean(),
           np.median(My[~np.eye(len(ks), dtype=bool)])))
    # 和真值同动作的方向对齐度 (预测偏离 vs 真值偏离, 逐动作)
    align = {a: float(up[a] @ uy[a]) for a in ks}
    print('  逐动作 预测偏离方向 vs 真值偏离方向 余弦:')
    for a, c in sorted(align.items(), key=lambda kv: -abs(kv[1])):
        print('    %-22s %+.3f' % (T.ACTION_CN.get(a, a), c))
