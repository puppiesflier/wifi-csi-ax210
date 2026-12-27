"""躺检测 (二分类): 特征 = 窗口统计 相对该受试者 stand 基线 的变化量 (部署合法).

部署流程: 开机站定 3~5s 记基线 -> 每窗算相对基线的 Δμ/Δstd -> 躺检测器。
训练: 受试者1 (cross 口径), 测试: 受试者3 (未见).
若 F1 高 => 做 "形态门控" 输出: 判躺 -> 输出躺姿模板, 否则用原模型输出。
"""
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def baseline(recs, subject):
    st = [r for r in recs if r['subject'] == subject and r['action'] == 'stand']
    return np.abs(np.concatenate([r['csi'] for r in st])).mean(0)   # (192,)


def build(recs, subject, stride=5, half=40):
    """特征 = [Δμ(相对基线), σ, |diff|], 上下文 ±half 帧."""
    base = baseline(recs_all, subject)
    X, y, ts = [], [], []
    for r in recs:
        if r['subject'] != subject:
            continue
        csi = np.abs(r['csi'])
        n = len(csi)
        for st in range(0, n - 20 + 1, stride):
            lo, hi = max(0, st - half), min(n, st + 20 + half)
            ctx = csi[lo:hi]
            mu = ctx.mean(0) - base                     # 相对基线的变化
            sd = ctx.std(0)
            df = np.abs(np.diff(csi[st:st + 20], axis=0)).mean(0)
            X.append(np.concatenate([mu, sd, df]).astype('float32'))
            y.append(1 if r['action'] == 'lie' else 0)
            ts.append((r['action'], r['file'], st))
    return np.stack(X), np.array(y), np.array(ts, dtype=object)


if __name__ == '__main__':
    recs_all = T.load_records(NEW)
    Xtr, ytr, _ = build(recs_all, 1)
    Xte, yte, _ = build(recs_all, 3)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    print("train %d (+lie %d) / test %d (+lie %d)"
          % (len(Xtr), ytr.sum(), len(Xte), yte.sum()))

    torch.manual_seed(0)
    clf = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
                        nn.Linear(64, 2))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    pw = torch.tensor([1.0, float((ytr == 0).sum()) / max(ytr.sum(), 1)]).float()
    for ep in range(60):
        clf.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(Xt[b]), yt[b], weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        logit = clf(torch.from_numpy(Xte))
        p = logit.argmax(1).numpy()
        pl = torch.softmax(logit, 1)[:, 1].numpy()      # 躺的软概率
    tp = float(((p == 1) & (yte == 1)).sum())
    fp = float(((p == 1) & (yte == 0)).sum())
    fn = float(((p == 0) & (yte == 1)).sum())
    print("\n躺检测 (train=受试者1, test=受试者3, 未见):")
    print("  recall %.3f  precision %.3f  F1 %.3f"
          % (tp / max(tp + fn, 1), tp / max(tp + fp, 1),
             2 * tp / max(2 * tp + fp + fn, 1)))
    thr = 0.5
    hard = (pl >= thr).astype(int)
    tp2 = float(((hard == 1) & (yte == 1)).sum())
    fp2 = float(((hard == 1) & (yte == 0)).sum())
    fn2 = float(((hard == 0) & (yte == 1)).sum())
    print("  软概率>=%.1f: recall %.3f  precision %.3f"
          % (thr, tp2 / max(tp2 + fn2, 1), tp2 / max(tp2 + fp2, 1)))
    # 每个动作文件里被判为躺的窗口占比 (应只有 lie 文件高)
    print("\n逐动作文件 被判躺占比:")
    for act in sorted(set(x[0] for x in _)) if False else []:
        pass
    files = {}
    for i, (a, f, st) in enumerate(_):
        files.setdefault((a, f), []).append(pl[i])
    for (a, f), v in sorted(files.items()):
        print("  %-20s %-18s p_lie 均值 %.3f  (n=%d)"
              % (T.ACTION_CN.get(a, a), f, np.mean(v), len(v)))
