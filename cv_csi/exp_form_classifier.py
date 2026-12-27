"""快速验证: CSI 能不能分出"大形态" (躺/坐/站/其余) —— 跨人 (train=受试者1, test=受试者3)。

动机: 回归模型向均值收缩, 躺下还预测半站 (lie PCK 0.502, 躺姿帧 0.224);
     但"躺着 vs 站着"是类间大形态差异, CSI 可能分得出来。
     若 lie 召回率高 => 可以做"形态分类 + 类模板"的分层输出, 让躺下至少输出躺姿。

特征: 窗口 amp 均值(192) + amp std(192) + diff 幅度统计, z-score 用 train 统计 (E3 教训)。
模型: 小 MLP (torch), 无深度玄学, 只看可分性。
"""
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
ACTIONS = T.ACTION_CN  # 动作中文名映射


def build(recs, stride=5):
    """窗口特征: amp 均值/std + 帧间差分能量 (全部 per-link L2 归一后)。"""
    X, y = [], []
    for r in recs:
        csi = r['csi']
        n = len(csi)
        for st in range(0, n - 20 + 1, stride):
            seg = csi[st:st + 20]
            mu = np.abs(seg).mean(0)
            sd = np.abs(seg).std(0)
            df = np.abs(np.diff(seg, axis=0)).mean(0)
            X.append(np.concatenate([mu, sd, df]).astype('float32'))
            y.append(r['action'])
    return np.stack(X), np.array(y)


def main():
    recs = T.load_records(NEW)
    train = [r for r in recs if r['subject'] == 1]
    test = [r for r in recs if r['subject'] == 3]
    Xtr, ytr = build(train)
    Xte, yte = build(test)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    acts = sorted(set(ytr.tolist()) | set(yte.tolist()))
    a2i = {a: i for i, a in enumerate(acts)}
    print("train %d / test %d 窗, %d 维特征, %d 类" % (len(Xtr), len(Xte), Xtr.shape[1], len(acts)))

    torch.manual_seed(0)
    clf = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
                        nn.Linear(64, len(acts)))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(np.array([a2i[a] for a in ytr])).long()
    for ep in range(80):
        clf.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        p = clf(torch.from_numpy(Xte)).argmax(1).numpy()
    yt_i = np.array([a2i[a] for a in yte])
    acc = float((p == yt_i).mean())
    print("\n跨人总体准确率: %.3f" % acc)
    print("\n逐类 recall / precision (test 受试者3):")
    for i, a in enumerate(acts):
        sel = yt_i == i
        pv = p == i
        rec = float((p[sel] == i).mean()) if sel.sum() else float('nan')
        prec = float((yt_i[pv] == i).mean()) if pv.sum() else float('nan')
        n = int(sel.sum())
        print("  %-22s recall %.3f  precision %.3f  (n=%d)"
              % (T.ACTION_CN.get(a, a), rec, prec, n))
    # 二分: 躺 vs 非躺
    lie_i = a2i['lie']
    pl = (p == lie_i)
    yl = (yt_i == lie_i)
    tp = float((pl & yl).sum()); fp = float((pl & ~yl).sum()); fn = float((~pl & yl).sum())
    print("\n躺 vs 非躺: recall %.3f  precision %.3f  F1 %.3f"
          % (tp / max(tp + fn, 1), tp / max(tp + fp, 1),
             2 * tp / max(2 * tp + fp + fn, 1)))


if __name__ == '__main__':
    main()
