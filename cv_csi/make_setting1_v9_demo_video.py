"""基于 v9 最终方案生成演示版视频 (放宽门控, 明确标注演示模式/非最终指标配置).

模型/动作判定/融合权重与 v9 最终方案一致:
    P_v9_final = 0.10 * v4-p12路径 + 0.90 * v9-p12路径 (val 选 w4=.10,w9=.90, λ=0)
    p12_mean, τ_v4=0.30, τ_v9=0.15, rest=action
演示模式仅做可视化调整:
    - 门控改用 v9 自身 df_z_rank 活跃头 (高斯平滑 k=31), 阈值 0.70 -> 0.08;
    - 门控去毛刺: 丢弃碎段, 只保留最早主激活段 (walk 类保留多峰);
    - 同一门控两路共用; 标题卡/每帧右上角持续标注"演示模式·非最终指标配置".
"""
import os.path as osp
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import make_setting1_v4_v7_videos as MV
import make_setting1_v4_v7_demo_videos as MD
import exp_setting1_A_postproc as AP   # A组 P0 后处理: 时序平滑 + 对称补全

RES = r'D:\WiFi-CSI\results'
ACT_CN = MV.ACT_CN
SEG = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
       '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
       '1left_and_right_walk3.npz', '2stand_1.npz']


def main():
    W, H, FPS = 1280, 720, 20
    thr = 0.08; tau4 = 0.30; tau9 = 0.15; w4, w9 = 0.10, 0.90
    work = MV.build_work()
    D4 = work['D4']
    D9 = MV.load_probs(osp.join(RES, 'setting1_v9_test_probs.npz'))
    for k in ('f', 'e', 's'):
        assert (D9[k] == D4[k]).all(), k
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    f, e, s = D4['f'], D4['e'], D4['s']
    pa9 = MV._pa_full(D9)
    pa6 = MV._pa_full(work['D6'])

    # 先校验最终评测配置重建与保存的 v9 final sel5 完全一致
    P4x = MV.decode_full(D4, pa6, 'box', 21, 'p12_mean', tau4, 0.7, 'action', tpl, rest)[0]
    P9x = MV.decode_full(D9, pa6, 'box', 21, 'p12_mean', tau9, 0.7, 'action', tpl, rest)[0]
    P_final = (w4 * P4x + w9 * P9x).astype('float32')
    z9 = np.load(osp.join(RES, 'setting1_v9_final_preds.npz'), allow_pickle=True)
    sel = (e % 5 == 4)
    assert (f[sel] == z9['f']).all() and (e[sel] == z9['e']).all()
    diff = float(np.abs(P_final[sel] - z9['P']).max())
    print('v9 final full-frame rebuild vs saved sel5 max diff = %.6f' % diff, flush=True)
    assert diff < 1e-4

    # 演示模式: 共用 v9 活跃头(高斯 k=31)阈值 0.08 + 去毛刺主门控
    P9, n9, a9, _ = MD.decode_demo(D9, pa9, 'gauss', 31, 'p12_mean', tau9, thr,
                                   'action', tpl, rest, do_clean=True)
    P4, n4, _, _ = MD.decode_demo(D4, pa9, 'gauss', 31, 'p12_mean', tau4, thr,
                                  'action', tpl, rest, do_clean=False,
                                  alpha_override=a9)
    P_main = (w4 * P4 + w9 * P9).astype('float32')

    out_path = osp.join(RES, 'WiFi姿态_Setting1_v9演示版_放宽门控.mp4')
    title = 'WiFi CSI → 人体姿态复原 · Setting 1 v9 演示版（放宽门控）'
    subtitle = '演示模式：v9 df_z_rank 活跃头（高斯 k=31）门控阈值 0.70→%.2f；动作判定/模板/融合权重同 v9 最终方案' % thr
    final_line = '最终评测配置（v6 门控, thr=0.70）：PCK@20 0.9054   MPJPE 0.0181   活跃角误差 17.97°   E1 0.573   E3 0.561'
    demo_line = '演示配置：v9 活跃头门控 thr=%.2f + 去毛刺；%.2f×v4-p12路径 + %.2f×v9-p12路径；τ_v9=%.2f / τ_v4=%.2f' % (
        thr, w4, w9, tau9, tau4)
    panel_label = 'v9 演示输出'
    footer = '演示模式（v9 df_z_rank 活跃头门控 thr=%.2f）：动作判定/模板/融合权重同 v9 最终方案；仅展示动作形态，非最终指标配置' % thr
    limit = '注意：v9 已修正 left_turn / sit / squat / right_lift 判定；walk 测试文件仍判为 front_walk；left_lift_2 活跃概率峰偏后（演示动作仅一次但时序晚）'

    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
    segs = []; all_pts = []
    for fh in SEG:
        path = work['rec_map'][fh]
        z = np.load(path, allow_pickle=True)
        kps, mask = MV.canon(np.asarray(z['kps'], dtype='float32'),
                             np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps); es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_m = P_main[idx]
        Y_seg = kps[es]; M_seg = mask[es]
        # A组面板 P0 后处理: 全帧 stride-1 窗口时序平滑 (k=31 对应 stride-5 的 k=7, ±15 帧) + 对称补全
        P_a_raw = work['PA_full'][idx]
        P_a = AP.smooth_files(P_a_raw, np.array([fh] * len(es)), es, 31)
        P_a, _ = AP.symmetry_fill(P_a, M_seg)
        pck_m = np.array([MV.pck_frame(P_m[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_a = np.array([MV.pck_frame(P_a[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg_m = float(np.nanmean(pck_m[s5])); avg_a = float(np.nanmean(pck_a[s5]))
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        nm9 = '/'.join(sorted(set(str(x) for x in n9[idx])))
        nm4 = '/'.join(sorted(set(str(x) for x in n4[idx])))
        if nm9 == nm4:
            pred_txt = '判定动作：%s' % ACT_CN.get(nm9, nm9)
        else:
            pred_txt = '动作判定：v9路=%s / v4路=%s' % (ACT_CN.get(nm9, nm9),
                                                     ACT_CN.get(nm4, nm4))
        segs.append(dict(fh=fh, subj=int(fh[0]), act_cn=ACT_CN.get(act_en, act_en),
                         es=es, P_m=P_m, P_a=P_a, Y=Y_seg, M=M_seg,
                         pck_m=pck_m, pck_a=pck_a, avg_m=avg_m, avg_a=avg_a,
                         pred_txt=pred_txt, act_ratio=float(np.mean(a9[idx]))))
        all_pts.extend([Y_seg, P_m, P_a])
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 250; px = [70, 505, 940]; py = 108; pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))
    print('v9 demo thr=%.2f bounds x[%.2f,%.2f] y[%.2f,%.2f]' % (
        thr, xmin, xmax, ymin, ymax), flush=True)

    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # 标题卡 4.5s
    for _ in range(int(4.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 78), title, fill=MV.FG, font=MV.font(36, True), anchor='mm')
        d.text((W // 2, 128), subtitle, fill=MV.YELLOW, font=MV.font(21), anchor='mm')
        d.rectangle([70, 156, W - 70, 222], outline=(200, 80, 80), width=2)
        d.text((W // 2, 176), '⚠ 演示模式：仅用于展示动作形态，以下放宽门控得到的 PCK/E1/E3 不代表最终成绩',
               fill=(255, 150, 150), font=MV.font(21, True), anchor='mm')
        d.text((W // 2, 206), final_line, fill=MV.SUB, font=MV.font(18), anchor='mm')
        d.line([(90, 242), (W - 90, 242)], fill=(80, 80, 84), width=1)
        d.text((W // 2, 282), demo_line, fill=MV.FG, font=MV.font(20), anchor='mm')
        d.text((W // 2, 340), '三面板：真值（绿）  /  %s（红）  /  A组回归+后处理（蓝）' % panel_label,
               fill=MV.FG, font=MV.font(23), anchor='mm')
        d.text((W // 2, 390), '测试集 9 个动作代表文件（按演示可见性挑选；共 %d 帧，20 fps 真实时间）'
               % sum(len(x['es']) for x in segs), fill=MV.SUB, font=MV.font(20), anchor='mm')
        d.text((W // 2, 446), '每段显示：真值动作 / 文件级动作判定 / 门控开启帧占比 / 逐帧 PCK / 文件平均 PCK',
               fill=MV.SUB, font=MV.font(20), anchor='mm')
        d.text((W // 2, 530), limit, fill=MV.YELLOW, font=MV.font(18), anchor='mm')
        d.text((W // 2, 600), '注：v9 最终模型 = 跨受试者合并 p12 与单受试者 p12 概率融合 + df_z_rank 活跃头；'
               '本片仅放宽门控并做去毛刺', fill=MV.SUB, font=MV.font(17), anchor='mm')
        write_img(img)

    # 逐段播放
    for seg in segs:
        fh = seg['fh']
        print('  %-26s frames %3d  avgPCK %.3f (A %.3f)  gate %.0f%%  %s' % (
            fh, len(seg['es']), seg['avg_m'], seg['avg_a'], seg['act_ratio'] * 100,
            seg['pred_txt']), flush=True)
        nfr = len(seg['es'])
        for k in range(nfr):
            img = Image.new('RGB', (W, H), MV.BG)
            d = ImageDraw.Draw(img)
            d.text((30, 20), '受试者%d · %s · %s' % (
                seg['subj'], seg['act_cn'], fh.replace('.npz', '')),
                fill=MV.FG, font=MV.font(27, True))
            d.text((W - 30, 22), '演示模式 · 非最终指标配置',
                   fill=(255, 150, 150), font=MV.font(20, True), anchor='ra')
            d.text((W - 30, 52), '文件平均 PCK：演示 %.3f  |  A组 %.3f   t=%.2fs / %.1fs' % (
                seg['avg_m'], seg['avg_a'], k / FPS, nfr / FPS),
                fill=MV.SUB, font=MV.font(18), anchor='ra')
            MV.draw_skel_fixed(d, seg['Y'][k], MV.GREEN, px[0], py, panel, cx, cy, scale)
            MV.draw_skel_fixed(d, seg['P_m'][k], MV.RED, px[1], py, panel, cx, cy, scale)
            MV.draw_skel_fixed(d, seg['P_a'][k], MV.BLUE, px[2], py, panel, cx, cy, scale)
            for j, (lab, col) in enumerate([('真值', MV.GREEN),
                                            (panel_label, MV.RED),
                                            ('A组回归+后处理', MV.BLUE)]):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col,
                       font=MV.font(21, True), anchor='mm')
            y0 = py + panel + 24
            d.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=MV.FG, font=MV.font(22, True))
            d.text((px[0], y0 + 36), seg['pred_txt'], fill=MV.FG, font=MV.font(20))
            d.text((px[0], y0 + 70), '门控开启帧占比 %.0f%%（演示阈值 %.2f）' % (
                seg['act_ratio'] * 100, thr), fill=MV.SUB, font=MV.font(19))
            d.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck_m'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[1], y0 + 36), '输出：活跃帧→动作模板 / 非活跃→rest 模板',
                   fill=MV.SUB, font=MV.font(17))
            d.text((px[2], y0), '逐帧 PCK@20 = %.3f' % seg['pck_a'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[2], y0 + 36), '对照基线（跨人训练）+ 时序平滑/对称补全', fill=MV.SUB, font=MV.font(16))
            d.line([(30, H - 118), (W - 30, H - 118)], fill=(70, 70, 74), width=1)
            d.text((30, H - 102), footer, fill=MV.FG, font=MV.font(18))
            d.text((30, H - 72), limit, fill=MV.YELLOW, font=MV.font(17))
            d.text((30, H - 40), '绿=真值，红=%s（演示门控阈值 %.2f），蓝=A组回归；本片仅用于展示动作形态'
                   % (panel_label, thr), fill=MV.SUB, font=MV.font(16))
            write_img(img)
        last = img
        for _ in range(7):
            write_img(last)

    # 结束卡
    for _ in range(int(2.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 225), 'Setting 1 v9 演示版（放宽门控 thr=%.2f）结束' % thr,
               fill=MV.FG, font=MV.font(34, True), anchor='mm')
        d.text((W // 2, 290), '演示模式 · 非最终指标配置', fill=(255, 150, 150),
               font=MV.font(26, True), anchor='mm')
        d.text((W // 2, 356), final_line, fill=MV.YELLOW, font=MV.font(20), anchor='mm')
        d.text((W // 2, 408), footer, fill=MV.SUB, font=MV.font(18), anchor='mm')
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
