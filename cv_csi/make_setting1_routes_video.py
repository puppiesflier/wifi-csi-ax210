"""Setting 1 四面板对照视频：原始（真值）/ 回归 A1 / 回归 P1 / 分类模板 v9（演示放宽门控）.

- 标题卡介绍 Setting 1（同人场景、按文件 70/15/15 划分、目标是姿态复原）。
- 原始 = 数据集姿态标注（真值）。
- 回归 A1 = A 组配方 + 角度损失 0.02（seed 42），全帧 stride-1 预测 + 后处理（平滑 k=31 + 对称补全）。
- 回归 P1 = A 组配方 + 角度损失 0.02 + 时序一致性 0.3（分块采样），同后处理。
- 分类模板 v9 = 演示模式（v9 活跃头高斯 k=31，门控 0.70→0.08 + 去毛刺）；动作判定/模板/权重同最终方案。
"""
import os.path as osp
import re
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import make_setting1_v4_v7_videos as MV
import make_setting1_v4_v7_demo_videos as MD
import exp_setting1_A_postproc as AP
import exp_setting1_A_v2_eval as E1
import train_wiflow_pose_ax210 as T

RES = r'D:\WiFi-CSI\results'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
ACT_CN = MV.ACT_CN
SEG = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
       '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
       '1left_and_right_walk3.npz', '2stand_1.npz']
KS = 31          # 全帧 stride-1 平滑核 (≈ stride-5 的 k=7, ±15 帧)
A1_DIR = osp.join(RES, 'wiflow_ax210_new_file_P1_A1')
P1_DIR = osp.join(RES, 'wiflow_ax210_new_file_P1')
C_P1 = (90, 190, 255)


def full_frames(model_dir, test_recs):
    """某回归模型的全帧 stride-1 预测 -> {(file, end): 后处理姿态}."""
    torch.set_num_threads(8)
    ck = torch.load(osp.join(model_dir, 'best_pose_model.pth'), map_location='cpu',
                    weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep)
    model.load_state_dict(ck['state_dict']); model.eval()
    ds = T.SeqDataset(test_recs, prep, stride=1, dual=True)
    ds.attach(prep)
    P, Y, M_ = T.predict(model, ds, dual=True)
    files = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples], dtype=object)
    frames = np.array([en for _, _, en in ds.samples], dtype=int)
    all_files = np.array([str(x) for x in files], dtype=object)
    Ps = AP.smooth_files(P.astype('float32'), all_files, frames, KS)
    Q, _ = AP.symmetry_fill(Ps, M_)
    print('%s: %d 帧 (best_epoch=%s)' % (osp.basename(model_dir), len(files), ck.get('best_epoch')),
          flush=True)
    return {(str(ff), int(ee)): Q[i] for i, (ff, ee) in enumerate(zip(files, frames))}


def main():
    W, H, FPS = 1280, 720, 20
    tau4, tau9, w4, w9 = 0.30, 0.15, 0.10, 0.90
    work = MV.build_work()
    D4 = work['D4']
    D9 = MV.load_probs(osp.join(RES, 'setting1_v9_test_probs.npz'))
    for k in ('f', 'e', 's'):
        assert (D9[k] == D4[k]).all(), k
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    f, e, s = D4['f'], D4['e'], D4['s']

    # ---- 分类模板 = v9 演示模式 (thr=0.08 + 去毛刺, 与 v9 演示版视频同配置) ----
    thr_demo = 0.08
    pa9 = MV._pa_full(D9)
    P9d, n9d, a9d, _ = MD.decode_demo(D9, pa9, 'gauss', 31, 'p12_mean', tau9, thr_demo,
                                     'action', tpl, rest, do_clean=True)
    P4d, _, _, _ = MD.decode_demo(D4, pa9, 'gauss', 31, 'p12_mean', tau4, thr_demo,
                                  'action', tpl, rest, do_clean=False, alpha_override=a9d)
    P_tpl = (w4 * P4d + w9 * P9d).astype('float32')
    print('演示门控: 全帧活跃占比 %.1f%%' % (100 * float(a9d.mean())), flush=True)

    # ---- 两条回归路线的全帧预测 + 后处理 ----
    recs = T.load_records(NEW)
    _, _, test_recs = T.split_file_level(recs, seed=42)
    A1 = full_frames(A1_DIR, test_recs)
    P1 = full_frames(P1_DIR, test_recs)
    n = len(f)

    def to_full(d):
        P = np.zeros((n, 15, 2), dtype='float32')
        found = np.zeros(n, dtype=bool)
        for i, (ff, ee) in enumerate(zip(f, e)):
            v = d.get((str(ff), int(ee)))
            if v is not None:
                P[i] = v; found[i] = True
        if (~found).any():
            for fh in np.unique(f):
                oo = np.flatnonzero(f == fh)
                oo = oo[np.argsort(e[oo])]
                bad = oo[~found[oo]]; good = oo[found[oo]]
                if len(bad) and len(good):
                    for j in bad:
                        k = int(np.argmin(np.abs(e[good] - e[j])))
                        P[j] = P[good[k]]
        print('全帧映射缺失 %d / %d' % (int((~found).sum()), n), flush=True)
        return P

    P_a1 = to_full(A1)
    P_p1 = to_full(P1)

    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
    segs = []; all_pts = []
    for fh in SEG:
        path = work['rec_map'][fh]
        z = np.load(path, allow_pickle=True)
        kps, mask = MV.canon(np.asarray(z['kps'], dtype='float32'),
                             np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps); es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_t = P_tpl[idx]; P_a = P_a1[idx]; P_p = P_p1[idx]
        Y_seg = kps[es]; M_seg = mask[es]
        pck_t = np.array([MV.pck_frame(P_t[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_a = np.array([MV.pck_frame(P_a[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_p = np.array([MV.pck_frame(P_p[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg_t = float(np.nanmean(pck_t[s5]))
        avg_a = float(np.nanmean(pck_a[s5]))
        avg_p = float(np.nanmean(pck_p[s5]))
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        acts_seg = sorted(set(str(x) for x in n9d[idx]))
        pred_en = '/'.join(acts_seg)
        segs.append(dict(fh=fh, subj=int(fh[0]), act_cn=ACT_CN.get(act_en, act_en),
                         es=es, P_t=P_t, P_a=P_a, P_p=P_p, Y=Y_seg, M=M_seg,
                         pck_t=pck_t, pck_a=pck_a, pck_p=pck_p,
                         avg_t=avg_t, avg_a=avg_a, avg_p=avg_p,
                         pred_txt='分类判定：%s' % ACT_CN.get(pred_en, pred_en),
                         gate=float(np.mean(a9d[idx]))))
        all_pts.extend([Y_seg, P_t, P_a, P_p])
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    allp = allp[np.isfinite(allp).all(1)]
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 240; px = [105, 382, 659, 936]; py = 118; pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))

    out_path = osp.join(RES, 'WiFi姿态_Setting1_原始_回归A1_回归P1_模板最优_对比_演示门控.mp4')
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---- 标题卡: 介绍 Setting 1 ----
    for _ in range(int(6.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 36), 'WiFi CSI → 人体姿态复原 · Setting 1', fill=MV.FG, font=MV.font(32, True), anchor='mm')
        d.text((W // 2, 76), '同一批受试者的跨动作姿态复原（按文件划分，不按人分组）', fill=MV.YELLOW,
               font=MV.font(21), anchor='mm')
        d.line([(70, 98), (W - 70, 98)], fill=(80, 80, 84), width=1)
        lines = [
            ('什么是 Setting 1', True, MV.FG),
            ('· 数据：3 位受试者 × 12 动作 × 3 遍 = 108 个 CSI 文件（20 fps，192 维 CSI，15 关节）', False, MV.SUB),
            ('· 划分：按文件随机 70/15/15（75 训练 / 16 验证 / 17 测试），不按受试者分组', False, MV.SUB),
            ('· 含义：训练集与测试集来自同一批人 → 模型已见过这些人的体型与 CSI 静态特征，', False, MV.SUB),
            ('         评估的是「同一批人、未见过的动作片段」上的姿态复原能力', False, MV.SUB),
            ('· 评估：逐帧对比 15 关节姿态，PCK@20 / MPJPE / 活跃关节角误差 / E1 幅度比 / E3 活跃关节 PCK', False, MV.SUB),
        ]
        y = 108
        for txt, bold, col in lines:
            d.text((76, y), txt, fill=col, font=MV.font(20 if bold else 18, bold))
            y += 32
        y += 2
        d.line([(70, y), (W - 70, y)], fill=(80, 80, 84), width=1)
        y += 8
        d.text((76, y), '四条对照路线（本片四面板）', fill=MV.FG, font=MV.font(20, True))
        y += 30
        cards = [
            ('原始（真值）', MV.GREEN, '数据集人体原始姿态标注', '作为所有模型的上限参照'),
            ('回归 A1（仅角度）', MV.BLUE, '逐帧连续回归坐标（无动作分类）', '角度损失 0.02 + 平滑/对称补全'),
            ('回归 P1（角度+时序）', C_P1, '逐帧连续回归坐标（无动作分类）', '角度 0.02 + 时序一致性 0.3'),
            ('分类模板 v9（演示）', MV.RED, '动作分类 + 门控(0.70→0.08)', '受试者动作模板，双路径融合'),
        ]
        for j, (nm, col, l1, l2) in enumerate(cards):
            x0 = 74 + j * 286
            d.rectangle([x0, y, x0 + 274, y + 92], outline=col, width=2)
            d.text((x0 + 10, y + 6), nm, fill=col, font=MV.font(16, True))
            d.text((x0 + 10, y + 34), l1, fill=MV.SUB, font=MV.font(13))
            d.text((x0 + 10, y + 58), l2, fill=MV.SUB, font=MV.font(13))
        y += 106
        d.text((76, y), '测试集整体成绩（17 文件 / 653 窗，后处理口径）：', fill=MV.FG, font=MV.font(18, True))
        y += 26
        for txt, col in (
            ('原始（真值）        —— 参照上限', MV.GREEN),
            ('回归 A1        PCK@20 0.8685  MPJPE 0.0260  活跃角 22.96°  全部角 9.26°  E1 0.421  E3 0.489', MV.BLUE),
            ('回归 P1        PCK@20 0.8343  MPJPE 0.0318  活跃角 20.46°  全部角 10.56°  E1 0.463  E3 0.581', C_P1),
            ('分类模板 v9   PCK@20 0.9054  MPJPE 0.0181  活跃角 17.97°  全部角 6.90°  E1 0.573  E3 0.561', MV.RED),
        ):
            d.text((76, y), txt, fill=col, font=MV.font(16))
            y += 24
        y += 4
        d.text((76, y), '注：两条回归路线逐帧输出；模板面板为演示模式（门控 0.70→0.08 + 去毛刺），仅展示动作形态，上表为 v9 最终配置成绩',
               fill=MV.SUB, font=MV.font(15))
        write_img(img)

    # ---- 逐段播放 ----
    for seg in segs:
        fh = seg['fh']
        print('  %-26s frames %3d  avgPCK A1 %.3f / P1 %.3f / v9(演示) %.3f  gate %.0f%%  %s' % (
            fh, len(seg['es']), seg['avg_a'], seg['avg_p'], seg['avg_t'],
            seg['gate'] * 100, seg['pred_txt']), flush=True)
        nfr = len(seg['es'])
        last = None
        for k in range(nfr):
            img = Image.new('RGB', (W, H), MV.BG)
            d = ImageDraw.Draw(img)
            d.text((26, 16), 'Setting 1 · 受试者%d · %s · %s' % (
                seg['subj'], seg['act_cn'], fh.replace('.npz', '')), fill=MV.FG, font=MV.font(24, True))
            d.text((W - 26, 16), '文件平均 PCK@20：A1 %.3f  |  P1 %.3f  |  模板(演示) %.3f' % (
                seg['avg_a'], seg['avg_p'], seg['avg_t']), fill=MV.SUB, font=MV.font(16), anchor='ra')
            d.text((W - 26, 40), '模板面板：演示模式（门控 0.70→%.2f + 去毛刺）' % thr_demo,
                   fill=(255, 150, 150), font=MV.font(15), anchor='ra')
            d.text((W - 26, 62), 't=%.2fs / %.2fs  (20 fps)' % (k / FPS, nfr / FPS),
                   fill=MV.SUB, font=MV.font(15), anchor='ra')
            MV.draw_skel_fixed(d, seg['Y'][k], MV.GREEN, px[0], py, panel, cx, cy, scale, width=3)
            MV.draw_skel_fixed(d, seg['P_a'][k], MV.BLUE, px[1], py, panel, cx, cy, scale, width=3)
            MV.draw_skel_fixed(d, seg['P_p'][k], C_P1, px[2], py, panel, cx, cy, scale, width=3)
            MV.draw_skel_fixed(d, seg['P_t'][k], MV.RED, px[3], py, panel, cx, cy, scale, width=3)
            labs = [('原始（真值）', MV.GREEN), ('回归 A1', MV.BLUE),
                    ('回归 P1', C_P1), ('模板 v9（演示）', MV.RED)]
            for j, (lab, col) in enumerate(labs):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col, font=MV.font(18, True), anchor='mm')
            y0 = py + panel + 20
            d.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=MV.FG, font=MV.font(19, True))
            d.text((px[0], y0 + 30), '原始姿态标注（用于评估）', fill=MV.SUB, font=MV.font(15))
            d.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck_a'][k], fill=MV.FG, font=MV.font(18, True))
            d.text((px[1], y0 + 30), '角度损失 + 平滑 k=%d/对称补全' % KS, fill=MV.SUB, font=MV.font(14))
            d.text((px[2], y0), '逐帧 PCK@20 = %.3f' % seg['pck_p'][k], fill=MV.FG, font=MV.font(18, True))
            d.text((px[2], y0 + 30), '角度+时序 + 平滑 k=%d/对称补全' % KS, fill=MV.SUB, font=MV.font(14))
            d.text((px[3], y0), '逐帧 PCK@20 = %.3f' % seg['pck_t'][k], fill=MV.FG, font=MV.font(18, True))
            d.text((px[3], y0 + 30), seg['pred_txt'], fill=MV.SUB, font=MV.font(14))
            d.text((px[3], y0 + 52), '门控开启 %.0f%%（演示阈值 %.2f）' % (seg['gate'] * 100, thr_demo),
                   fill=MV.SUB, font=MV.font(14))
            d.line([(26, H - 112), (W - 26, H - 112)], fill=(70, 70, 74), width=1)
            d.text((26, H - 104), 'Setting 1：同一批 3 位受试者、按文件 70/15/15 划分（不按人分组）；测试集为同批受试者的未见动作片段',
                   fill=MV.FG, font=MV.font(15))
            d.text((26, H - 78), '回归 A1（仅角度损失）：test PCK 0.8685 / 活跃角 22.96° / lie 0.717    回归 P1（角度+时序）：test PCK 0.8343 / 活跃角 20.46° / lie 0.811',
                   fill=MV.BLUE, font=MV.font(15))
            d.text((26, H - 52), '回归 P1 特点：躺姿更好、幅度比更高(E1 0.463 vs 0.421)，但 both_lift/squat 因分块采样回退',
                   fill=C_P1, font=MV.font(15))
            d.text((26, H - 26), '模板 v9（演示口径：门控 0.70→0.08 + 去毛刺）；最终配置(thr=0.70) test PCK 0.9054 / 活跃角 17.97°',
                   fill=MV.RED, font=MV.font(15))
            write_img(img)
            last = img
        for _ in range(7):
            write_img(last)

    # ---- 结束卡 ----
    for _ in range(int(3.0 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 130), 'Setting 1 对照小结', fill=MV.FG, font=MV.font(32, True), anchor='mm')
        d.text((W // 2, 186), '同一批受试者（按文件划分）的跨动作姿态复原', fill=MV.YELLOW, font=MV.font(21), anchor='mm')
        d.line([(110, 214), (W - 110, 214)], fill=(80, 80, 84), width=1)
        d.text((W // 2, 252), '原始（真值）  —— 参照上限',
               fill=MV.GREEN, font=MV.font(18), anchor='mm')
        d.text((W // 2, 292), '回归 A1   PCK@20 0.8685   MPJPE 0.0260   活跃角 22.96°   全部角 9.26°   E1 0.421   E3 0.489',
               fill=MV.BLUE, font=MV.font(18), anchor='mm')
        d.text((W // 2, 330), '回归 P1   PCK@20 0.8343   MPJPE 0.0318   活跃角 20.46°   全部角 10.56°   E1 0.463   E3 0.581',
               fill=C_P1, font=MV.font(18), anchor='mm')
        d.text((W // 2, 368), '分类模板 v9   PCK@20 0.9054   MPJPE 0.0181   活跃角 17.97°   全部角 6.90°   E1 0.573   E3 0.561',
               fill=MV.RED, font=MV.font(18), anchor='mm')
        d.text((W // 2, 420), '回归路线逐帧连续输出；模板路线在活跃门控下输出动作模板（非活跃帧回到静息模板）',
               fill=MV.SUB, font=MV.font(17), anchor='mm')
        d.text((W // 2, 460), '模板面板为演示模式（门控 0.70→0.08 + 去毛刺），仅展示动作形态；上列成绩为最终配置(thr=0.70)结果',
               fill=(255, 150, 150), font=MV.font(16), anchor='mm')
        d.text((W // 2, 512), '测试集：17 文件 / 653 窗口（stride 5，e%5=4）；后处理口径 = 时序平滑 k=7 + 对称补全',
               fill=MV.SUB, font=MV.font(15), anchor='mm')
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
