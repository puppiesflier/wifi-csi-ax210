"""诊断: 旧模型在重采数据上为什么掉这么多?
旧模型 (x_dual_ampdiff, 旧数据 train=受试1, val=受试2, test=受试3):
    旧受试3  PCK@20 = 0.7419  MPJPE = 0.0382
    重采受试3 PCK@20 = 0.4274  MPJPE = 0.0703

要查的假设:
    H1 特征尺度漂移: 旧的 csi_mean/csi_std 在新数据上把特征缩偏了
    H2 人级常数偏置 (standing pose / 输出偏置): 新受试3 的站立姿态不同
    H3 物理信道路径改变: CSI 指纹 (逐通道均值模式) 变了
    H4 模型输出结构错位: 是不是所有动作一起掉, 还是只有某些动作
    H5 窗口/标签一致性: kps 对齐或 canonical 化有无差异
"""
import sys
import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T
from make_video_ax210 import load_model

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
OLD = T.DATA
CK = r'D:\WiFi-CSI\results\wiflow_ax210_x_dual_ampdiff'


def stats(x):
    return float(np.mean(x)), float(np.std(x))


def main():
    recs_old = T.load_records(OLD)
    recs_new = T.load_records(NEW)
    _, _, te_old = T.split_cross_subject(recs_old)
    _, _, te_new = T.split_cross_subject(recs_new)

    model, prep, info, ck = load_model(CK)
    print('旧模型 prep: feat=%s norm=%s  mean_pose[:3]=%s'
          % (prep.get('feat'), prep.get('norm'),
             np.round(prep['mean_pose'][:3], 3).tolist()))
    print()

    # ---------- H1: 特征尺度 ----------
    print('=' * 96)
    print('H1 特征尺度: 旧预处理 (z-score 参数) 在新数据上是否偏移')
    print('=' * 96)
    for tag, recs in (('旧受试3', te_old), ('新受试3', te_new)):
        ds = T.SeqDataset(recs, prep, dual=info['dual']); ds.attach(prep)
        # 取一批真实的标准化后特征
        X = []
        for i in range(0, min(len(ds), 120), 6):
            b = ds[i]
            if info['dual']:
                X.append(b[0].numpy()); X.append(b[1].numpy())
            else:
                X.append(b[0].numpy())
        X = np.concatenate(X).astype(np.float32)
        print('  %-6s  标准化后特征: 均值 %+.3f  标准差 %.3f   '
              '逐维均值绝对值中位数 %.3f'
              % (tag, float(np.mean(X)), float(np.std(X)),
                 float(np.median(np.abs(X.mean(0))))))
    print("  理想: 均值~0 标准差~1 (旧数据上 z-score 后应如此)")
    print()

    # ---------- H2/H4: 逐动作 + 偏置 ----------
    print('=' * 96)
    print('H2/H4 逐动作 PCK@20 (旧模型, 分别测旧受试3 与新受试3)')
    print('=' * 96)
    THR = 0.2 * 218 / 1000.0

    def per_action(recs):
        ds = T.SeqDataset(recs, prep, dual=info['dual']); ds.attach(prep)
        pred, y, mask = T.predict(model, ds, dual=info['dual'])
        act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        out = {}
        for a in sorted(set(act.tolist())):
            sel = act == a
            d = np.linalg.norm(pred[sel] - y[sel], axis=-1)
            sc = np.linalg.norm(y[sel][:, 2] - y[sel][:, 12], axis=-1)
            ok = mask[sel] & (sc > .05)[:, None]
            out[a] = (float((d[ok] <= THR).mean()) if ok.any() else np.nan,
                      float(d[mask[sel]].mean()) if mask[sel].any() else np.nan)
        return out, ds, pred, y, mask

    a_old, ds_o, po, yo, mo = per_action(te_old)
    a_new, ds_n, pn, yn, mn = per_action(te_new)
    print('  %-20s %14s %14s' % ('动作', '旧受试3', '新受试3'))
    for a in sorted(set(a_old) & set(a_new)):
        print('  %-20s  %.4f/%.3f  %.4f/%.3f'
              % (a, a_old[a][0], a_old[a][1], a_new[a][0], a_new[a][1]))
    print('  (格式: PCK@20 / MPJPE)')

    # ---------- 偏置: 输出 - 真值 的逐关节均值 ----------
    print()
    print('=' * 96)
    print('H2 人级常数偏置: pred - y 的平均 (逐关节平均, 单位=canonical)')
    print('=' * 96)
    for tag, ds, p, y, m in (('旧受试3', ds_o, po, yo, mo),
                             ('新受试3', ds_n, pn, yn, mn)):
        diff = (p - y).mean(0)  # (15,2)
        print('  %-6s  bias 均值 %.4f   RMS %.4f   最大值 %.4f'
              % (tag, float(np.abs(diff).mean()),
                 float(np.sqrt((diff ** 2).mean())), float(np.abs(diff).max())))
    # 逐受试者的支撑姿态差
    print()
    print('  自校准检验: 用「新受试3 自己 stand 帧的模型输出」当原点')
    print('  (这个偏置是不是可以事后消掉?)')
    for tag, ds, p, y in (('旧受试3', ds_o, po, yo), ('新受试3', ds_n, pn, yn)):
        act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
        st = act == 'stand'
        if st.sum():
            bias = p[st].mean(0) - y[st].mean(0)
            p2 = p - bias[None]
            d0 = np.linalg.norm(p - y, axis=-1).mean()
            d1 = np.linalg.norm(p2 - y, axis=-1).mean()
            print('    %-6s 原 MPJPE %.4f -> 减 bias 后 %.4f  '
                  '(bias RMS %.4f)' % (tag, d0, d1,
                                      float(np.sqrt((bias ** 2).mean()))))
    print()

    # ---------- H3: CSI 指纹 ----------
    print('=' * 96)
    print('H3 CSI 指纹: 逐通道幅度均值模板 的相关性 (旧受试3 vs 新受试3)')
    print('=' * 96)

    def fingerprint(recs):
        v = []
        for r in recs:
            if r['action'] == 'stand':
                v.append(np.abs(r['csi']).mean(0))
        return np.mean(v, 0) if v else None

    fo, fn = fingerprint(te_old), fingerprint(te_new)
    print('  旧受试3 模板 shape %s   新受试3 模板 shape %s'
          % (None if fo is None else fo.shape, None if fn is None else fn.shape))
    if fo is not None and fn is not None:
        print('  两者相关 r = %.4f' % float(np.corrcoef(fo, fn)[0, 1]))
        print('  旧模板 幅度范围 [%.2f, %.2f] 均值 %.2f'
              % (fo.min(), fo.max(), fo.mean()))
        print('  新模板 幅度范围 [%.2f, %.2f] 均值 %.2f'
              % (fn.min(), fn.max(), fn.mean()))
    # 也看同一个受试者(旧1)的指纹与旧3的对比作为参照
    f1 = fingerprint([r for r in recs_old if r['subject'] == 1])
    if f1 is not None and fo is not None:
        print('  参照: 旧受试1 vs 旧受试3 指纹相关 r = %.4f'
              % float(np.corrcoef(f1, fo)[0, 1]))

    print()
    print('=' * 96)
    print('H5 数据一致性: 旧/新 受试3 的标签统计')
    print('=' * 96)
    for tag, recs in (('旧受试3', te_old), ('新受试3', te_new)):
        n = len(recs)
        fr = np.mean([len(r['ts']) for r in recs])
        dev = []
        for r in recs:
            rf = r['kps'][:20].mean(0)
            dev.append(np.linalg.norm(r['kps'] - rf, axis=-1).mean(1))
        dev = np.concatenate(dev)
        print('  %-6s 文件 %d  平均帧数 %.0f  偏离中位 %.4f  max %.4f'
              % (tag, n, fr, float(np.median(dev)), float(dev.max())))


if __name__ == '__main__':
    main()
