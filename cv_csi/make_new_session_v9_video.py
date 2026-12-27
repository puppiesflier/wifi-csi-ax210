"""今晚新采集连续 CSI 上的分类模板 v9 预测对比视频.

三面板: 真值（绿） / 新 v9（new_tata+tata 混合重训，红） / 旧 v9（仅 new_tata，橙）.
每帧显示: 逐帧 PCK@20、动作判定、门控开/关；底部两条门控时间条 + 当前时间游标.
"""
import glob
import json
import os.path as osp
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import make_setting1_v4_v7_videos as MV

RES = r'D:\WiFi-CSI\results'
ACT_CN = MV.ACT_CN
FILES = ['1test1', '1test2', '1test3', '2test1', '2test2', '3test1', '3test2']
C_OLD = (255, 190, 90)


def load_one(fh):
    z = np.load(osp.join(RES, 'test_session_v9_mixed_pred_%s.npz' % fh), allow_pickle=True)
    zo = np.load(osp.join(RES, 'test_session_v9_pred_%s.npz' % fh), allow_pickle=True)
    d = dict(Y=z['Y'].astype('float32'), M=z['mask'].astype(bool),
             pred=z['pred'].astype('float32'), alpha=z['alpha'], cls=np.array([str(x) for x in z['pred_cls']]),
             pred_o=zo['pred'].astype('float32'), alpha_o=zo['alpha'],
             cls_o=np.array([str(x) for x in zo['pred_cls']]), n=len(z['Y']))
    d['pck'] = np.array([MV.pck_frame(d['pred'][i], d['Y'][i], d['M'][i]) for i in range(d['n'])])
    d['pck_o'] = np.array([MV.pck_frame(d['pred_o'][i], d['Y'][i], d['M'][i]) for i in range(d['n'])])
    return d


def main():
    W, H, FPS = 1280, 720, 20
    seqs = {fh: load_one(fh) for fh in FILES}
    # 全局坐标范围
    pts = []
    for fh in FILES:
        d = seqs[fh]
        pts.extend([d['Y'].reshape(-1, 2), d['pred'].reshape(-1, 2), d['pred_o'].reshape(-1, 2)])
    allp = np.concatenate(pts, 0)
    allp = allp[np.isfinite(allp).all(1)]
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 240; px = [105, 495, 885]; py = 118; pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))
    print('bounds x[%.2f,%.2f] y[%.2f,%.2f]' % (xmin, xmax, ymin, ymax), flush=True)

    out_path = osp.join(RES, 'WiFi姿态_新session_新v9_vs_旧v9_预测对比.mp4')
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---------- 标题卡 ----------
    for _ in range(int(6.0 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 52), 'Setting 1 分类模板 v9 · 新采集连续 CSI 测试对比', fill=MV.FG,
               font=MV.font(30, True), anchor='mm')
        d.text((W // 2, 96), '3 位受试者 · 7 段连续录制（2026-12-24 晚，20 fps，192 维 CSI，带相机真值）',
               fill=MV.YELLOW, font=MV.font(20), anchor='mm')
        d.line([(70, 122), (W - 70, 122)], fill=(80, 80, 84), width=1)
        lines = [
            ('两条 v9 模板路线（解码相同：k=81, τ=0.15；门控 v6 pa box21 > 0.70）', True, MV.FG),
            ('· 旧 v9：仅用 new_tata（2026-12-16，108 文件）训练 —— 同场次划分下 test PCK 0.9054，但换场次失效', False, C_OLD),
            ('· 新 v9：用 new_tata + tata（2026-12-14 另一场次，88 文件）共 196 文件混合重训', False, MV.RED),
            ('', False, MV.SUB),
            ('为什么做这个对比', True, MV.FG),
            ('· Setting 1 官方协议是“同一场次内随机分文件”，模型会依赖当场静态 CSI 指纹；换场次后旧 v9 门控基本不开、分类乱判', False, MV.SUB),
            ('· 混合两场数据训练是为了让分类/活跃头见过更多采集条件，检验能否恢复跨场次可用性', False, MV.SUB),
            ('· 结论先看：新 v9 门控部分恢复（8%~92%），但仍明显把动作判成 bend / front_walk，受试者3 过激活', False, MV.YELLOW),
            ('· 说明仅靠再加一个场次不足，仍需少样本自适应 / 域泛化（详见 10_问题发现与解决）', False, MV.SUB),
            ('', False, MV.SUB),
            ('三面板：真值（绿） / 新 v9 混合重训（蓝） / 旧 v9 仅 new_tata（橙）', True, MV.FG),
            ('每个文件 45~131 秒，20 fps 真实时间播放；底部为两条门控时间条（蓝=新v9，橙=旧v9）', False, MV.SUB),
        ]
        y = 150
        for txt, bold, col in lines:
            d.text((80, y), txt, fill=col, font=MV.font(19 if bold else 16, bold))
            y += 34 if bold else 28
        write_img(img)

    # ---------- 逐文件 ----------
    stats = {}
    for fh in FILES:
        d = seqs[fh]
        n = d['n']
        valid = np.arange(n) >= 19
        s5 = valid & ((np.arange(n) % 5) == 4)
        avg = float(np.nanmean(d['pck'][s5])); avg_o = float(np.nanmean(d['pck_o'][s5]))
        gate = float(np.mean(d['alpha'])); gate_o = float(np.mean(d['alpha_o']))
        print('%-7s n=%d avgPCK new %.3f old %.3f gate new %.0f%% old %.0f%%' % (
            fh, n, avg, avg_o, gate * 100, gate_o * 100), flush=True)
        stats[fh] = dict(n=n, pck_new=avg, pck_old=avg_o, gate_new=gate, gate_old=gate_o)
        # 门控时间条
        bx0, bx1 = 40, W - 40
        last = None
        for i in range(n):
            img = Image.new('RGB', (W, H), MV.BG)
            dr = ImageDraw.Draw(img)
            dr.text((28, 16), '新采集连续 CSI · 受试者 %s · %s   t=%.1fs / %.1fs' % (
                fh[0], fh, i / FPS, n / FPS), fill=MV.FG, font=MV.font(24, True))
            dr.text((W - 28, 18), '文件平均 PCK@20（stride5）：新v9 %.3f  |  旧v9 %.3f' % (avg, avg_o),
                    fill=MV.SUB, font=MV.font(16), anchor='ra')
            dr.text((W - 28, 42), '门控开启：新v9 %.0f%%  |  旧v9 %.0f%%' % (gate * 100, gate_o * 100),
                    fill=MV.SUB, font=MV.font(15), anchor='ra')
            MV.draw_skel_fixed(dr, d['Y'][i], MV.GREEN, px[0], py, panel, cx, cy, scale, width=3)
            MV.draw_skel_fixed(dr, d['pred'][i], MV.RED, px[1], py, panel, cx, cy, scale, width=3)
            MV.draw_skel_fixed(dr, d['pred_o'][i], C_OLD, px[2], py, panel, cx, cy, scale, width=3)
            for j, (lab, col) in enumerate((('真值（相机姿态）', MV.GREEN),
                                            ('新 v9（混合重训）', MV.RED),
                                            ('旧 v9（仅 new_tata）', C_OLD))):
                dr.text((px[j] + panel // 2, py - 14), lab, fill=col, font=MV.font(18, True), anchor='mm')
            y0 = py + panel + 22
            dr.text((px[0], y0), '真值动作无标签（连续录制）', fill=MV.FG, font=MV.font(17, True))
            dr.text((px[0], y0 + 28), '真值 kps 来自相机，仅用于评估', fill=MV.SUB, font=MV.font(14))
            if i >= 19:
                j = i - 19
                cm = d['cls'][j]; co = d['cls_o'][j]
                am = d['alpha'][j] > 0.5; ao = d['alpha_o'][j] > 0.5
                dr.text((px[1], y0), '逐帧 PCK@20 = %.3f' % d['pck'][i], fill=MV.FG, font=MV.font(17, True))
                dr.text((px[1], y0 + 26), '判定：%s  门控：%s' % (ACT_CN.get(cm, cm), '开' if am else '关'),
                        fill=MV.RED if am else MV.SUB, font=MV.font(15))
                dr.text((px[2], y0), '逐帧 PCK@20 = %.3f' % d['pck_o'][i], fill=MV.FG, font=MV.font(17, True))
                dr.text((px[2], y0 + 26), '判定：%s  门控：%s' % (ACT_CN.get(co, co), '开' if ao else '关'),
                        fill=C_OLD if ao else MV.SUB, font=MV.font(15))
            # 门控时间条
            ty = H - 84
            dr.text((bx0, ty - 22), '门控时间条（蓝=新v9，橙=旧v9；亮=开）', fill=MV.SUB, font=MV.font(14))
            for row, (al, col) in enumerate(((d['alpha'], MV.RED), (d['alpha_o'], C_OLD))):
                yy = ty + row * 16
                dr.line([(bx0, yy + 6), (bx1, yy + 6)], fill=(60, 60, 64), width=2)
                # 连续开段
                a = np.asarray(al) > 0.5
                k = 0
                while k < len(a):
                    if a[k]:
                        s = k
                        while k < len(a) and a[k]:
                            k += 1
                        x0 = bx0 + (s + 19) / n * (bx1 - bx0); x1 = bx0 + (k + 19) / n * (bx1 - bx0)
                        dr.rectangle([x0, yy, max(x1, x0 + 2), yy + 12], fill=col)
                    else:
                        k += 1
            cxp = bx0 + i / n * (bx1 - bx0)
            dr.line([(cxp, ty - 4), (cxp, ty + 34)], fill=MV.FG, width=2)
            dr.text((28, H - 26), 'Setting 1 v9 · 新采集连续 CSI 测试 · 模板路线：活跃门控 + 12 类动作 → 受试者动作模板 / rest 模板',
                    fill=MV.SUB, font=MV.font(14))
            write_img(img)
            last = img
        for _ in range(6):
            write_img(last)

    # ---------- 结束卡 ----------
    for _ in range(int(4.0 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 60), '新采集连续 CSI · 新 v9 vs 旧 v9 逐文件结果', fill=MV.FG, font=MV.font(28, True), anchor='mm')
        d.line([(60, 92), (W - 60, 92)], fill=(80, 80, 84), width=1)
        y = 112
        d.text((70, y), '文件', fill=MV.SUB, font=MV.font(17, True))
        d.text((230, y), '帧数', fill=MV.SUB, font=MV.font(17, True))
        d.text((340, y), '新v9 平均PCK', fill=MV.RED, font=MV.font(17, True))
        d.text((540, y), '旧v9 平均PCK', fill=C_OLD, font=MV.font(17, True))
        d.text((740, y), '新v9 门控开启', fill=MV.RED, font=MV.font(17, True))
        d.text((940, y), '旧v9 门控开启', fill=C_OLD, font=MV.font(17, True))
        y += 34
        for fh in FILES:
            s = stats[fh]
            d.text((70, y), fh, fill=MV.FG, font=MV.font(18))
            d.text((235, y), '%d' % s['n'], fill=MV.SUB, font=MV.font(17))
            d.text((360, y), '%.3f' % s['pck_new'], fill=MV.RED, font=MV.font(18, True))
            d.text((560, y), '%.3f' % s['pck_old'], fill=C_OLD, font=MV.font(18, True))
            d.text((775, y), '%.0f%%' % (s['gate_new'] * 100), fill=MV.RED, font=MV.font(18))
            d.text((975, y), '%.0f%%' % (s['gate_old'] * 100), fill=C_OLD, font=MV.font(18))
            y += 32
        y += 12
        d.text((70, y), '说明：新 v9 = new_tata(108) + tata(88) 混合重训；旧 v9 = 仅 new_tata 训练。', fill=MV.SUB, font=MV.font(16))
        d.text((70, y + 28), '两者分类都仍偏向 bend / front_walk，受试者 3 新 v9 过激活（86%~92%，PCK 0.40）→ 跨场次问题尚未解决。',
               fill=MV.YELLOW, font=MV.font(16))
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)
    with open(osp.join(RES, 'new_session_v9_video_stats.json'), 'w', encoding='utf-8') as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
