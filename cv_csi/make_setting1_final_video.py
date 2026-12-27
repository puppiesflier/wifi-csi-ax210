"""Setting 1 最终对照视频：原始（真值）/ 回归最优 A 组 / 分类模板最优 v9（演示放宽门控）.

- 原始 = 数据集姿态标注（真值）。
- 回归最优 A 组 = results/wiflow_ax210_new_file_boneonly（自配配方 + 骨骼损失 0.2），
  全帧 stride-1 预测 + P0 后处理（时序平滑 k=31 ≈ stride-5 的 k=7，±15 帧；遮挡对称补全）。
- 分类模板最优 v9 = v9 最终方案（动作判定/模板/权重 0.10×v4-p12 + 0.90×v9-p12 不变），
  演示模式：活跃头高斯 k=31，门控阈值 0.70→0.08 + 去毛刺（仅展示动作形态）。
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
KS = 31
A_DIR = osp.join(RES, 'wiflow_ax210_new_file_boneonly')


def full_frames(model_dir, test_recs):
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
    thr_demo = 0.08
    work = MV.build_work()
    D4 = work['D4']
    D9 = MV.load_probs(osp.join(RES, 'setting1_v9_test_probs.npz'))
    for k in ('f', 'e', 's'):
        assert (D9[k] == D4[k]).all(), k
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    f, e, s = D4['f'], D4['e'], D4['s']
    pa6 = MV._pa_full(work['D6'])

    # 最终配置对齐校验 (仅用于确认标题卡成绩口径)
    P4x = MV.decode_full(D4, pa6, 'box', 21, 'p12_mean', tau4, 0.7, 'action', tpl, rest)[0]
    P9x, _, _, _ = MV.decode_full(D9, pa6, 'box', 21, 'p12_mean', tau9, 0.7, 'action', tpl, rest)
    P_final = (w4 * P4x + w9 * P9x).astype('float32')
    z9 = np.load(osp.join(RES, 'setting1_v9_final_preds.npz'), allow_pickle=True)
    sel = (e % 5 == 4)
    assert (np.array([str(x) for x in f[sel]]) == z9['f']).all() and (e[sel] == z9['e']).all()
    diff = float(np.abs(P_final[sel] - z9['P']).max())
    print('v9 final full-frame rebuild vs saved sel5 max diff = %.6f' % diff, flush=True)
    assert diff < 1e-4

    # 模板面板: 演示模式 (thr=0.08 + 去毛刺)
    pa9 = MV._pa_full(D9)
    P9d, n9d, a9d, _ = MD.decode_demo(D9, pa9, 'gauss', 31, 'p12_mean', tau9, thr_demo,
                                     'action', tpl, rest, do_clean=True)
    P4d, _, _, _ = MD.decode_demo(D4, pa9, 'gauss', 31, 'p12_mean', tau4, thr_demo,
                                  'action', tpl, rest, do_clean=False, alpha_override=a9d)
    P_tpl = (w4 * P4d + w9 * P9d).astype('float32')
    print('演示门控: 全帧活跃占比 %.1f%%' % (100 * float(a9d.mean())), flush=True)

    recs = T.load_records(NEW)
    _, _, test_recs = T.split_file_level(recs, seed=42)
    A = full_frames(A_DIR, test_recs)
    n = len(f)
    P_a_full = np.zeros((n, 15, 2), dtype='float32')
    found = np.zeros(n, dtype=bool)
    for i, (ff, ee) in enumerate(zip(f, e)):
        v = A.get((str(ff), int(ee)))
        if v is not None:
            P_a_full[i] = v; found[i] = True
    print('A组 全帧映射缺失 %d / %d' % (int((~found).sum()), n), flush=True)
    if (~found).any():
        for fh in np.unique(f):
            oo = np.flatnonzero(f == fh); oo = oo[np.argsort(e[oo])]
            bad = oo[~found[oo]]; good = oo[found[oo]]
            if len(bad) and len(good):
                for j in bad:
                    k = int(np.argmin(np.abs(e[good] - e[j])))
                    P_a_full[j] = P_a_full[good[k]]

    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
    segs = []; all_pts = []
    for fh in SEG:
        z = np.load(work['rec_map'][fh], allow_pickle=True)
        kps, mask = MV.canon(np.asarray(z['kps'], dtype='float32'),
                             np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps); es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_t = P_tpl[idx]; P_a = P_a_full[idx]
        Y_seg = kps[es]; M_seg = mask[es]
        pck_t = np.array([MV.pck_frame(P_t[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_a = np.array([MV.pck_frame(P_a[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg_t = float(np.nanmean(pck_t[s5])); avg_a = float(np.nanmean(pck_a[s5]))
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        pred_en = '/'.join(sorted(set(str(x) for x in n9d[idx])))
        segs.append(dict(fh=fh, subj=int(fh[0]), act_cn=ACT_CN.get(act_en, act_en),
                         es=es, P_t=P_t, P_a=P_a, Y=Y_seg, M=M_seg,
                         pck_t=pck_t, pck_a=pck_a, avg_t=avg_t, avg_a=avg_a,
                         pred_txt='分类判定：%s' % ACT_CN.get(pred_en, pred_en),
                         gate=float(np.mean(a9d[idx]))))
        all_pts.extend([Y_seg, P_t, P_a])
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    allp = allp[np.isfinite(allp).all(1)]
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 250; px = [70, 505, 940]; py = 118; pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))

    out_path = osp.join(RES, 'WiFi姿态_Setting1_最优模型对照_原始_回归A组_模板v9.mp4')
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---- 标题卡 ----
    for _ in range(int(6.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 46), 'WiFi CSI → 人体姿态复原 · Setting 1 最优模型对照', fill=MV.FG,
               font=MV.font(32, True), anchor='mm')
        d.text((W // 2, 92), '同一批受试者的跨动作姿态复原（按文件划分，不按人分组）', fill=MV.YELLOW,
               font=MV.font(21), anchor='mm')
        d.line([(80, 116), (W - 80, 116)], fill=(80, 80, 84), width=1)
        lines = [
            ('什么是 Setting 1', True, MV.FG),
            ('· 数据：3 位受试者 × 12 动作 × 3 遍 = 108 个 CSI 文件（20 fps，192 维 CSI，15 关节）', False, MV.SUB),
            ('· 划分：按文件随机 70/15/15（75 训练 / 16 验证 / 17 测试），不按受试者分组', False, MV.SUB),
            ('· 含义：训练集与测试集来自同一批人 → 模型已见过这些人的体型与 CSI 静态特征，', False, MV.SUB),
            ('         评估的是「同一批人、未见过的动作片段」上的姿态复原能力', False, MV.SUB),
            ('· 评估：逐帧对比 15 关节姿态，PCK@20 / MPJPE / 活跃关节角误差 / E1 幅度比 / E3 活跃关节 PCK', False, MV.SUB),
        ]
        y = 140
        for txt, bold, col in lines:
            d.text((80, y), txt, fill=col, font=MV.font(20 if bold else 18, bold))
            y += 33
        y += 4
        d.line([(80, y), (W - 80, y)], fill=(80, 80, 84), width=2)
        y += 12
        d.text((80, y), '三条对照路线（本片三面板）', fill=MV.FG, font=MV.font(21, True))
        y += 36
        cards = [
            ('原始（真值）', MV.GREEN, '数据集人体原始姿态标注', '作为所有模型的上限参照'),
            ('回归最优 · A 组', MV.BLUE, '逐帧连续回归 15 关节坐标（无动作分类）', '自配配方+骨骼损失 0.2，P0 后处理'),
            ('分类模板最优 · v9', MV.RED, '动作分类 + 活跃门控 + 受试者动作模板', 'v4/v9 双路径融合（面板为演示门控）'),
        ]
        for j, (nm, col, l1, l2) in enumerate(cards):
            x0 = 80 + j * 378
            d.rectangle([x0, y, x0 + 360, y + 96], outline=col, width=2)
            d.text((x0 + 12, y + 8), nm, fill=col, font=MV.font(20, True))
            d.text((x0 + 12, y + 42), l1, fill=MV.SUB, font=MV.font(14))
            d.text((x0 + 12, y + 66), l2, fill=MV.SUB, font=MV.font(14))
        y += 114
        d.text((80, y), '测试集整体成绩（17 文件 / 653 窗，后处理口径）：', fill=MV.FG, font=MV.font(19, True))
        y += 30
        d.text((80, y), '  原始（真值）   —— 参照上限', fill=MV.GREEN, font=MV.font(17))
        y += 26
        d.text((80, y), '  回归最优 A 组   PCK@20 0.8131   MPJPE 0.0288   活跃角 23.64°   全部角 13.61°   E1 0.554   E3 0.536',
               fill=MV.BLUE, font=MV.font(17))
        y += 26
        d.text((80, y), '  分类模板 v9    PCK@20 0.9054   MPJPE 0.0181   活跃角 17.97°   全部角 6.90°   E1 0.573   E3 0.561',
               fill=MV.RED, font=MV.font(17))
        y += 34
        d.text((80, y), '注：回归 A 组逐帧输出；模板面板为演示模式（门控 0.70→0.08 + 去毛刺），仅展示动作形态，上表为 v9 最终配置（thr=0.70）成绩',
               fill=MV.SUB, font=MV.font(15))
        write_img(img)

    # ---- 逐段播放 ----
    for seg in segs:
        fh = seg['fh']
        print('  %-26s frames %3d  avgPCK A组 %.3f / v9(演示) %.3f  gate %.0f%%  %s' % (
            fh, len(seg['es']), seg['avg_a'], seg['avg_t'], seg['gate'] * 100, seg['pred_txt']), flush=True)
        nfr = len(seg['es'])
        last = None
        for k in range(nfr):
            img = Image.new('RGB', (W, H), MV.BG)
            d = ImageDraw.Draw(img)
            d.text((30, 18), 'Setting 1 · 受试者%d · %s · %s' % (
                seg['subj'], seg['act_cn'], fh.replace('.npz', '')), fill=MV.FG, font=MV.font(26, True))
            d.text((W - 30, 18), '文件平均 PCK@20：回归最优 A组 %.3f  |  分类模板 v9(演示) %.3f' % (
                seg['avg_a'], seg['avg_t']), fill=MV.SUB, font=MV.font(18), anchor='ra')
            d.text((W - 30, 44), '模板面板：演示模式（门控 0.70→%.2f + 去毛刺）' % thr_demo,
                   fill=(255, 150, 150), font=MV.font(16), anchor='ra')
            d.text((W - 30, 68), 't=%.2fs / %.2fs  (20 fps)' % (k / FPS, nfr / FPS),
                   fill=MV.SUB, font=MV.font(16), anchor='ra')
            MV.draw_skel_fixed(d, seg['Y'][k], MV.GREEN, px[0], py, panel, cx, cy, scale)
            MV.draw_skel_fixed(d, seg['P_a'][k], MV.BLUE, px[1], py, panel, cx, cy, scale)
            MV.draw_skel_fixed(d, seg['P_t'][k], MV.RED, px[2], py, panel, cx, cy, scale)
            labs = [('原始（真值）', MV.GREEN), ('回归最优 A 组', MV.BLUE), ('分类模板最优 v9（演示）', MV.RED)]
            for j, (lab, col) in enumerate(labs):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col, font=MV.font(20, True), anchor='mm')
            y0 = py + panel + 22
            d.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=MV.FG, font=MV.font(21, True))
            d.text((px[0], y0 + 32), '原始姿态标注（用于评估）', fill=MV.SUB, font=MV.font(17))
            d.text((px[0], y0 + 62), '两路世界坐标输出均与此真值逐帧对比', fill=MV.SUB, font=MV.font(15))
            d.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck_a'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[1], y0 + 32), '连续回归输出 + 平滑 k=%d / 对称补全' % KS, fill=MV.SUB, font=MV.font(16))
            d.text((px[2], y0), '逐帧 PCK@20 = %.3f' % seg['pck_t'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[2], y0 + 32), seg['pred_txt'], fill=MV.SUB, font=MV.font(16))
            d.text((px[2], y0 + 58), '门控开启帧 %.0f%%（演示阈值 %.2f）' % (seg['gate'] * 100, thr_demo),
                   fill=MV.SUB, font=MV.font(15))
            d.line([(30, H - 106), (W - 30, H - 106)], fill=(70, 70, 74), width=1)
            d.text((30, H - 92), 'Setting 1：同一批 3 位受试者、按文件 70/15/15 划分（不按人分组）；测试集来自同一批受试者的未见动作片段',
                   fill=MV.FG, font=MV.font(17))
            d.text((30, H - 64), '回归最优 A 组：逐帧连续回归坐标（自配配方+骨骼损失 0.2 + 时序平滑/对称补全） → test PCK 0.8131 / 活跃角 23.64°',
                   fill=MV.BLUE, font=MV.font(16))
            d.text((30, H - 36), '分类模板 v9（演示口径）：门控 0.70→0.08 + 去毛刺展示动作形态；最终配置(thr=0.70) test PCK 0.9054 / 活跃角 17.97°',
                   fill=MV.RED, font=MV.font(16))
            write_img(img)
            last = img
        for _ in range(7):
            write_img(last)

    # ---- 结束卡 ----
    for _ in range(int(3.0 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 150), 'Setting 1 最优模型对照小结', fill=MV.FG, font=MV.font(34, True), anchor='mm')
        d.text((W // 2, 210), '同一批受试者（按文件划分）的跨动作姿态复原', fill=MV.YELLOW, font=MV.font(22), anchor='mm')
        d.line([(120, 240), (W - 120, 240)], fill=(80, 80, 84), width=1)
        d.text((W // 2, 282), '回归最优 A 组   PCK@20 0.8131   MPJPE 0.0288   活跃角 23.64°   全部角 13.61°   E1 0.554   E3 0.536',
               fill=MV.BLUE, font=MV.font(19), anchor='mm')
        d.text((W // 2, 322), '分类模板 v9    PCK@20 0.9054   MPJPE 0.0181   活跃角 17.97°   全部角 6.90°   E1 0.573   E3 0.561',
               fill=MV.RED, font=MV.font(19), anchor='mm')
        d.text((W // 2, 366), '原始（真值）为参照上限；回归路线逐帧输出，模板路线在活跃门控下输出动作模板',
               fill=MV.SUB, font=MV.font(17), anchor='mm')
        d.text((W // 2, 406), '模板面板为演示模式（门控 0.70→0.08 + 去毛刺），仅展示动作形态；上列成绩为最终配置(thr=0.70)结果',
               fill=(255, 150, 150), font=MV.font(17), anchor='mm')
        d.text((W // 2, 460), '测试集：17 文件 / 653 窗口（stride 5，e%5=4）；回归后处理 = 时序平滑 k=7 + 对称补全',
               fill=MV.SUB, font=MV.font(16), anchor='mm')
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
