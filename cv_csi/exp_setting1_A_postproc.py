"""Setting 1 回归 A 组 P0 后处理: 时序平滑 + 遮挡侧对称补全 (零重训).

- 时序平滑: 文件内按帧序对预测骨架做居中滑动平均 (k 窗口, 窗口级, stride=5);
- 对称补全: 对真值掩码无效的关节 (遮挡/未标注), 用同帧另一侧对应关节沿躯干中线镜像补全;
  仅修改无效关节, 不影响掩码内指标, 目的是修正"遮挡腿/臂停在站姿附近"的视觉形态.
- 选择: k 在 val 上选 (PCK 为主), test 仅报告; 输出日志/JSON/后处理预测 npz/对比图.
"""
import json
import os.path as osp
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import make_setting1_v4_v7_videos as MV  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
PAIRS = [(2, 5), (3, 6), (4, 7), (9, 12), (10, 13), (11, 14)]  # R<->L: 肩 肘 腕 髋 膝 踝
NAMES = ['Nose', 'Neck', 'RSh', 'RElb', 'RWr', 'LSh', 'LElb', 'LWr', 'MidHip',
         'RHip', 'RKnee', 'RAnk', 'LHip', 'LKnee', 'LAnk']


def smooth_files(P, files, frames, k):
    """文件内按帧序居中滑动平均 (k=1 原样返回)."""
    out = P.copy()
    if k <= 1:
        return out
    for fh in np.unique(files):
        ii = np.flatnonzero(files == fh)
        oo = ii[np.argsort(frames[ii])]
        seg = P[oo]
        cs = np.concatenate([np.zeros((1,) + seg.shape[1:], seg.dtype), np.cumsum(seg, 0)], 0)
        half = k // 2
        for j in range(len(oo)):
            lo = max(0, j - half); hi = min(len(oo), j + half + 1)
            out[oo[j]] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def mirror_points(pts, a, b):
    """将 pts (N,2) 关于直线 a-b 镜像."""
    v = b - a
    nv = np.linalg.norm(v)
    if nv < 1e-6:
        return pts.copy()
    v = v / nv
    d = pts - a[None]
    proj = (d @ v)[:, None] * v[None]
    return a[None] + 2.0 * proj - d


def symmetry_fill(P, M_):
    """对 mask 无效的关节用同帧对侧有效关节镜像补全 (原地副本返回)."""
    Q = P.copy()
    filled = np.zeros(M_.shape, dtype=bool)
    for i in range(len(P)):
        a = P[i, 8].astype('float64'); b = P[i, 1].astype('float64')  # MidHip, Neck
        for r, l in PAIRS:
            if (not M_[i, r]) and M_[i, l]:
                Q[i, r] = mirror_points(P[i, l][None].astype('float64'), a, b)[0]
                filled[i, r] = True
            elif (not M_[i, l]) and M_[i, r]:
                Q[i, l] = mirror_points(P[i, r][None].astype('float64'), a, b)[0]
                filled[i, l] = True
    return Q, filled


def ev(P, Y, M_, S, REF):
    return M.eval_combined(P, Y, M_, S, REF)


def fmt(r):
    return 'PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
        r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'])


def knee_angle(pose, mask, side):
    """side: 'R' or 'L'; 返回膝屈曲角 (度, 无效 nan)."""
    pa, pok = T.joint_angles(pose[None], mask[None])
    names = [n for n, _, _, _ in T.ANGLE_TRIPLES] + [n for n, _, _, _ in T.ORIENT_DEFS]
    idx = {n: i for i, n in enumerate(names)}
    key = 'R膝屈曲' if side == 'R' else 'L膝屈曲'
    j = idx[key]
    return float(pa[0, j]) if pok[0, j] else float('nan')


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    log = []

    def lg(x=''):
        print(x, flush=True); log.append(x)

    data = {}
    for split, path in (('val', osp.join(RES, 'preds_val_A_group.npz')),
                        ('test', osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'))):
        z = np.load(path, allow_pickle=True)
        P = z['pred'].astype('float32')
        files = np.array([str(x) for x in z['src']], dtype=object)
        frames = z['frame'].astype(int)
        S = z['subject'].astype(int)
        if 'Y' in z:
            Y, M_ = z['Y'].astype('float32'), z['mask'].astype(bool)
            acts = np.array([str(x) for x in z['action']], dtype=object)
        else:
            Y = np.stack([rmap[f]['kps'][int(e)] for f, e in zip(files, frames)]).astype('float32')
            M_ = np.stack([rmap[f]['label_mask'][int(e)] for f, e in zip(files, frames)])
            acts = np.array([rmap[f]['action'] for f in files], dtype=object)
        data[split] = dict(P=P, Y=Y, M=M_, S=S, files=files, frames=frames, acts=acts)
        lg('[%s] raw: %s  (n=%d)' % (split, fmt(ev(P, Y, M_, S, REF)), len(P)))

    # ---- 1) 时序平滑: val 上选 k ----
    ks = [1, 3, 5, 7, 9, 11, 13]
    lg('\n== 时序平滑 (val 选 k, test 仅报告) ==')
    tab = {}
    for split in ('val', 'test'):
        d = data[split]
        tab[split] = {}
        for k in ks:
            Ps = smooth_files(d['P'], d['files'], d['frames'], k)
            r = ev(Ps, d['Y'], d['M'], d['S'], REF)
            tab[split][k] = r
            if split == 'val':
                lg('  val  k=%2d %s' % (k, fmt(r)))
    best_k = max(ks, key=lambda k: tab['val'][k]['pck'])
    lg('  val 选中 k=%d' % best_k)
    for k in ks:
        lg('  test k=%2d %s' % (k, fmt(tab['test'][k])))
    for split in ('val', 'test'):
        r0, rb = tab[split][1], tab[split][best_k]
        lg('  %s 平滑增益 (k=%d): PCK %+.4f MPE %+.4f angA %+.2f angAll %+.2f E1 %+.3f E3 %+.3f' % (
            split, best_k, rb['pck'] - r0['pck'], rb['mpjpe'] - r0['mpjpe'],
            rb['ang'] - r0['ang'], rb['ang_all'] - r0['ang_all'],
            rb['e1'] - r0['e1'], rb['e3'] - r0['e3']))

    # ---- 2) 对称补全 (在平滑后) ----
    lg('\n== 对称补全 (仅改掩码无效关节) ==')
    out = {}
    for split in ('val', 'test'):
        d = data[split]
        Ps = smooth_files(d['P'], d['files'], d['frames'], best_k)
        Q, filled = symmetry_fill(Ps, d['M'])
        rs = ev(Ps, d['Y'], d['M'], d['S'], REF)
        rq = ev(Q, d['Y'], d['M'], d['S'], REF)
        diff = max(abs(rs[x] - rq[x]) for x in ('pck', 'mpjpe', 'ang', 'ang_all', 'e1', 'e3'))
        lg('  %s 平滑后 vs 平滑+对称补全 指标最大差 %.6f (预期 0: 仅改无效关节)' % (split, diff))
        lg('  %s 补全关节数: 每窗 %.2f 个 / 总 %d; 按动作:' % (
            split, filled.sum() / len(Q), filled.sum()))
        for a in sorted(set(d['acts'].tolist())):
            ma = d['acts'] == a
            fc = filled[ma]
            if fc.sum() == 0:
                continue
            jc = {NAMES[j]: int(fc[:, j].sum()) for j in range(15) if fc[:, j].sum() > 0}
            lg('    %-22s 补全 %4d 关节  %s' % (a, fc.sum(), jc))
        # 躺姿: 补全前后无效侧膝角 (不受掩码限制, 强制评估左腿)
        ml = (d['acts'] == 'lie')
        if ml.any():
            rows = np.flatnonzero(ml & (~d['M'][:, 13]) & d['M'][:, 10])
            if len(rows):
                raw_k, new_k, ref_k = [], [], []
                for i in rows:
                    m_all = d['M'][i].copy(); m_all[[12, 13, 14]] = True
                    raw_k.append(knee_angle(d['P'][i], m_all, 'L'))
                    new_k.append(knee_angle(Q[i], m_all, 'L'))
                    ref_k.append(knee_angle(Q[i], d['M'][i], 'R'))
                raw_k = np.array(raw_k); new_k = np.array(new_k); ref_k = np.array(ref_k)
                ok = np.isfinite(raw_k) & np.isfinite(new_k) & np.isfinite(ref_k)
                if ok.any():
                    lg('    lie 中左膝无效 %d 窗: 原始预测左膝角 %.0f°±%.0f -> 补全后 %.0f°±%.0f (镜像右膝 %.0f°±%.0f)' % (
                        int(ok.sum()), np.nanmean(raw_k[ok]), np.nanstd(raw_k[ok]),
                        np.nanmean(new_k[ok]), np.nanstd(new_k[ok]),
                        np.nanmean(ref_k[ok]), np.nanstd(ref_k[ok])))
        out[split] = dict(P=Q, Ps=Ps, filled=filled)
        np.savez_compressed(
            osp.join(RES, 'setting1_A_group_postproc_%s.npz' % split),
            pred=d['P'], pred_sm=Ps, pred_sm_sym=Q.astype('float32'),
            filled=filled, src=d['files'], frame=d['frames'], subject=d['S'],
            k=np.array(best_k))

    # ---- 3) 逐动作 (test): 原始 vs 平滑+补全 ----
    lg('\n== test 逐动作: 原始 -> 平滑+补全 (k=%d) ==' % best_k)
    d = data['test']
    for a in sorted(set(d['acts'].tolist())):
        ma = d['acts'] == a
        r0 = ev(d['P'][ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        rq = ev(out['test']['P'][ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        lg('  %-22s PCK %.4f -> %.4f  angA %5.1f -> %5.1f  angAll %5.1f -> %5.1f  E3 %.3f -> %.3f' % (
            a, r0['pck'], rq['pck'], r0['ang'], rq['ang'], r0['ang_all'], rq['ang_all'],
            r0['e3'], rq['e3']))
    lg('\n== val 逐动作: 原始 -> 平滑+补全 (k=%d) ==' % best_k)
    d = data['val']
    for a in sorted(set(d['acts'].tolist())):
        ma = d['acts'] == a
        r0 = ev(d['P'][ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        rq = ev(out['val']['P'][ma], d['Y'][ma], d['M'][ma], d['S'][ma], REF)
        lg('  %-22s PCK %.4f -> %.4f  angA %5.1f -> %5.1f  angAll %5.1f -> %5.1f  E3 %.3f -> %.3f' % (
            a, r0['pck'], rq['pck'], r0['ang'], rq['ang'], r0['ang_all'], rq['ang_all'],
            r0['e3'], rq['e3']))

    # ---- 4) 躺姿对比图 (test 2lie1 差帧) ----
    try:
        d = data['test']
        sel_frames = [199, 239, 264]
        fh = '2lie1.npz'
        imap = {(str(f), int(e)): i for i, (f, e) in enumerate(zip(d['files'], d['frames']))}
        picks = [imap[(fh, e)] for e in sel_frames if (fh, e) in imap]
        if picks:
            W, H = 1020, 740
            img = Image.new('RGB', (W, H), MV.BG)
            dr = ImageDraw.Draw(img)
            dr.text((W // 2, 26), 'A组回归 躺姿帧: 真值 / 原始预测 / 平滑+对称补全 (k=%d)' % best_k,
                    fill=MV.FG, font=MV.font(22, True), anchor='mm')
            panel = 210; xs = [50, 370, 690]; pad = 8
            allp = np.concatenate([d['Y'][picks].reshape(-1, 2), d['P'][picks].reshape(-1, 2),
                                   out['test']['P'][picks].reshape(-1, 2)], 0)
            xmin, xmax = float(np.quantile(allp[:, 0], .01)), float(np.quantile(allp[:, 0], .99))
            ymin, ymax = float(np.quantile(allp[:, 1], .01)), float(np.quantile(allp[:, 1], .99))
            cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
            scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                        (panel - 2 * pad) / max(ymax - ymin, 1e-6))
            for r_i, pi in enumerate(picks):
                y0 = 60 + r_i * 220
                for j, (lab, col, pose) in enumerate((
                        ('真值', MV.GREEN, d['Y'][pi]),
                        ('原始', MV.BLUE, d['P'][pi]),
                        ('平滑+补全', MV.RED, out['test']['P'][pi]))):
                    MV.draw_skel_fixed(dr, pose, col, xs[j], y0, panel, cx, cy, scale, width=3)
                    dr.text((xs[j] + 4, y0 + 2), '%s f%d' % (lab, sel_frames[r_i]),
                            fill=col, font=MV.font(14, True))
                dr.text((xs[2] + panel + 10, y0 + panel // 2 - 20),
                        'PCK %.2f' % MV.pck_frame(d['P'][pi], d['Y'][pi], d['M'][pi]),
                        fill=MV.BLUE, font=MV.font(15, True))
                dr.text((xs[2] + panel + 10, y0 + panel // 2 + 6),
                        '-> %.2f' % MV.pck_frame(out['test']['P'][pi], d['Y'][pi], d['M'][pi]),
                        fill=MV.RED, font=MV.font(15, True))
            png = osp.join(RES, 'A组回归_躺姿后处理对比.png')
            img.save(png)
            lg('\n对比图已保存: %s' % png)
    except Exception as e:  # 可视化失败不影响指标
        lg('对比图生成失败: %r' % (e,))

    with open(osp.join(RES, 'setting1_A_postproc.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    with open(osp.join(RES, 'setting1_A_postproc_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(best_k=best_k,
                       val={str(k): tab['val'][k] for k in ks},
                       test={str(k): tab['test'][k] for k in ks}), fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
