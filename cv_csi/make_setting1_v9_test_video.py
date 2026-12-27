"""Setting 1 v9 在官方 15% 测试集（new_tata test 17 文件, 653 窗）上的预测视频.

- 解码: v9 最终方案 (0.10×v4-p12 + 0.90×v9-p12, τ4=0.30/τ9=0.15, rest=action),
  演示模式门控 (v9 活跃头高斯 k=31, 阈值 0.70→0.08 + 去毛刺) 让动作形态可见;
  标题/每帧右上/结束卡标注"演示门控，非最终指标配置"，最终指标为 thr=0.70 口径.
- 面板: 真值（绿）/ v9 预测（蓝）; 每帧显示逐帧 PCK、文件级判定、门控开/关 + 底部门控时间条.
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

RES = r'D:\WiFi-CSI\results'
ACT_CN = MV.ACT_CN


def main():
    W, H, FPS = 1280, 720, 20
    thr_demo = 0.08; tau4, tau9, w4, w9 = 0.30, 0.15, 0.10, 0.90
    work = MV.build_work()
    D4 = work['D4']
    D9 = MV.load_probs(osp.join(RES, 'setting1_v9_test_probs.npz'))
    for k in ('f', 'e', 's'):
        assert (D9[k] == D4[k]).all(), k
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    f, e, s = D4['f'], D4['e'], D4['s']
    pa9 = MV._pa_full(D9)
    P9d, n9d, a9d, _ = MD.decode_demo(D9, pa9, 'gauss', 31, 'p12_mean', tau9, thr_demo,
                                     'action', tpl, rest, do_clean=True)
    P4d, _, _, _ = MD.decode_demo(D4, pa9, 'gauss', 31, 'p12_mean', tau4, thr_demo,
                                  'action', tpl, rest, do_clean=False, alpha_override=a9d)
    P_tpl = (w4 * P4d + w9 * P9d).astype('float32')
    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
    files = sorted(set(str(x) for x in f))
    print('test files: %d, windows: %d' % (len(files), len(f)), flush=True)

    segs = []; all_pts = []
    for fh in files:
        z = np.load(work['rec_map'][fh], allow_pickle=True)
        kps, mask = MV.canon(np.asarray(z['kps'], dtype='float32'),
                             np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps); es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_m = P_tpl[idx]; Y_seg = kps[es]; M_seg = mask[es]
        pck = np.array([MV.pck_frame(P_m[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg = float(np.nanmean(pck[s5]))
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        pred_en = '/'.join(sorted(set(str(x) for x in n9d[idx])))
        gate = float(np.mean(a9d[idx]))
        ok = (pred_en == act_en)
        segs.append(dict(fh=fh, subj=int(fh[0]), act_cn=ACT_CN.get(act_en, act_en),
                         es=es, P=P_m, Y=Y_seg, M=M_seg, pck=pck, avg=avg,
                         pred_cn=ACT_CN.get(pred_en, pred_en), ok=ok, gate=gate,
                         alpha=np.asarray(a9d[idx])))
        all_pts.extend([Y_seg, P_m])
        print('  %-26s frames %4d avgPCK %.3f gate %.0f%% %s 判定=%s (%s)' % (
            fh, len(es), avg, gate * 100, 'OK ' if ok else 'ERR', pred_en, act_en), flush=True)
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    allp = allp[np.isfinite(allp).all(1)]
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 300; px = [180, 770]; py = 120; pad = 14
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))

    out_path = osp.join(RES, 'WiFi姿态_Setting1_v9_官方测试集17文件_预测视频.mp4')
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---------- 标题卡 ----------
    for _ in range(int(5.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 48), 'Setting 1 分类模板最优 v9 · 测试集（15%）预测视频', fill=MV.FG,
               font=MV.font(32, True), anchor='mm')
        d.text((W // 2, 92), '官方 Setting 1 同口径随机文件划分：108 文件 → 75 训练 / 16 验证 / 17 测试（test 653 窗）',
               fill=MV.YELLOW, font=MV.font(19), anchor='mm')
        d.line([(70, 118), (W - 70, 118)], fill=(80, 80, 84), width=1)
        lines = [
            ('测试集：17 个文件（受试者 1/2/3 各若干，包含 9 类动作），本片按文件顺序逐帧播放全部 17 个文件', MV.FG),
            ('v9 最终方案：0.10×v4-p12 路径 + 0.90×v9-p12 路径，τ4=0.30 / τ9=0.15，rest=action', MV.FG),
            ('最终配置（v6 门控, thr=0.70）测试集指标：PCK@20 0.9054 / MPJPE 0.0181 / 活跃角 17.97° / 全部角 6.90° / E1 0.573 / E3 0.561', MV.FG),
            ('', MV.SUB),
            ('注意：本片为展示动作形态，门控使用演示模式（v9 活跃头高斯 k=31，阈值 0.70→0.08 + 去毛刺），', (255, 150, 150)),
            ('     逐帧 PCK 与文件平均 PCK 按演示口径计算，不代表最终指标配置成绩；最终指标以上行 thr=0.70 为准。', (255, 150, 150)),
            ('', MV.SUB),
            ('面板：真值（绿） / v9 预测（蓝）', True),
            ('文件级判定：17 个测试文件中 13 个判对（4 个错判：2 个 walk→front_walk、left_lift→right_lift、both_lift→left_turn）', MV.SUB),
            ('每帧显示：逐帧 PCK@20、文件级判定动作、门控开/关；底部为门控时间条（亮=开）', MV.SUB),
        ]
        y = 152
        for txt, col in lines:
            d.text((80, y), txt, fill=col if isinstance(col, tuple) else MV.SUB,
                   font=MV.font(19 if col is True else 17, col is True))
            y += 36 if col is True else 31
        write_img(img)

    # ---------- 逐文件 ----------
    for seg in segs:
        nfr = len(seg['es'])
        last = None
        for k in range(nfr):
            img = Image.new('RGB', (W, H), MV.BG)
            dr = ImageDraw.Draw(img)
            dr.text((28, 16), 'Setting 1 测试集 · 受试者%d · %s · %s   t=%.1fs/%.1fs' % (
                seg['subj'], seg['act_cn'], seg['fh'], k / FPS, nfr / FPS),
                fill=MV.FG, font=MV.font(23, True))
            dr.text((W - 28, 16), '模板面板：演示门控 0.70→%.2f + 去毛刺（非最终指标配置）' % thr_demo,
                    fill=(255, 150, 150), font=MV.font(15), anchor='ra')
            dr.text((W - 28, 40), '文件平均 PCK@20(演示口径) %.3f   |   判定：%s（%s）' % (
                seg['avg'], seg['pred_cn'], '正确' if seg['ok'] else '误判'),
                fill=MV.GREEN if seg['ok'] else MV.YELLOW, font=MV.font(16), anchor='ra')
            MV.draw_skel_fixed(dr, seg['Y'][k], MV.GREEN, px[0], py, panel, cx, cy, scale, width=4)
            MV.draw_skel_fixed(dr, seg['P'][k], MV.RED, px[1], py, panel, cx, cy, scale, width=4)
            dr.text((px[0] + panel // 2, py - 16), '真值（相机姿态）', fill=MV.GREEN,
                    font=MV.font(22, True), anchor='mm')
            dr.text((px[1] + panel // 2, py - 16), 'v9 预测（模板）', fill=MV.RED,
                    font=MV.font(22, True), anchor='mm')
            y0 = py + panel + 26
            dr.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=MV.FG, font=MV.font(22, True))
            dr.text((px[0], y0 + 36), '原始姿态标注（用于评估）', fill=MV.SUB, font=MV.font(17))
            dr.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck'][k], fill=MV.FG, font=MV.font(22, True))
            am = seg['alpha'][k] > 0.5
            dr.text((px[1], y0 + 36), '门控：%s（%s）' % ('开 → 动作模板' if am else '关 → 静息模板', seg['pred_cn']),
                    fill=MV.RED if am else MV.SUB, font=MV.font(17))
            # 门控时间条
            ty = H - 96; bx0, bx1 = 40, W - 40
            dr.text((bx0, ty - 24), '门控开启时间条（亮=动作模板，暗=静息模板）  开启占比 %.0f%%（演示阈值 %.2f）' % (
                seg['gate'] * 100, thr_demo), fill=MV.SUB, font=MV.font(15))
            dr.line([(bx0, ty + 6), (bx1, ty + 6)], fill=(60, 60, 64), width=2)
            a = seg['alpha'] > 0.5
            kk = 0
            while kk < len(a):
                if a[kk]:
                    st = kk
                    while kk < len(a) and a[kk]:
                        kk += 1
                    x0 = bx0 + st / nfr * (bx1 - bx0); x1 = bx0 + kk / nfr * (bx1 - bx0)
                    dr.rectangle([x0, ty, max(x1, x0 + 2), ty + 12], fill=MV.RED)
                else:
                    kk += 1
            cxp = bx0 + k / nfr * (bx1 - bx0)
            dr.line([(cxp, ty - 4), (cxp, ty + 18)], fill=MV.FG, width=2)
            dr.text((28, H - 30), 'Setting 1 v9 最终方案 · 演示门控 thr=%.2f（动作判定/模板/融合权重同最终方案）；最终配置 thr=0.70 test PCK 0.9054 / 活跃角 17.97°' % thr_demo,
                    fill=MV.SUB, font=MV.font(14))
            write_img(img)
            last = img
        for _ in range(6):
            write_img(last)

    # ---------- 结束卡 ----------
    n_ok = sum(1 for x in segs if x['ok'])
    pck_all = float(np.nanmean(np.concatenate([x['pck'] for x in segs])))
    for _ in range(int(3.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 60), 'Setting 1 v9 · 测试集（17 文件）小结', fill=MV.FG, font=MV.font(30, True), anchor='mm')
        d.text((W // 2, 102), '最终配置（thr=0.70）：PCK@20 0.9054 / MPJPE 0.0181 / 活跃角 17.97° / 全部角 6.90° / E1 0.573 / E3 0.561',
               fill=MV.YELLOW, font=MV.font(18), anchor='mm')
        d.text((W // 2, 134), '演示门控口径（thr=%.2f）：全测试集逐帧平均 PCK %.4f；文件级判定 %d/%d 正确' % (
            thr_demo, pck_all, n_ok, len(segs)), fill=MV.SUB, font=MV.font(17), anchor='mm')
        y = 176
        d.text((70, y), '文件', fill=MV.SUB, font=MV.font(16, True))
        d.text((330, y), '真值动作', fill=MV.FG, font=MV.font(16, True))
        d.text((520, y), '判定', fill=MV.FG, font=MV.font(16, True))
        d.text((760, y), '平均PCK(演示)', fill=MV.FG, font=MV.font(16, True))
        d.text((980, y), '门控开启', fill=MV.FG, font=MV.font(16, True))
        y += 28
        for seg in segs:
            col = MV.GREEN if seg['ok'] else MV.YELLOW
            d.text((70, y), seg['fh'].replace('.npz', ''), fill=MV.FG, font=MV.font(15))
            d.text((330, y), seg['act_cn'], fill=MV.SUB, font=MV.font(15))
            d.text((520, y), seg['pred_cn'] + ('' if seg['ok'] else '  ✗'), fill=col, font=MV.font(15, not seg['ok']))
            d.text((770, y), '%.3f' % seg['avg'], fill=MV.FG, font=MV.font(15))
            d.text((990, y), '%.0f%%' % (seg['gate'] * 100), fill=MV.SUB, font=MV.font(15))
            y += 26
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
