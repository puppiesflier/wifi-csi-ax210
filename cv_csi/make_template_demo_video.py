"""演示视频：同人「活跃检测 + 动作分类 → 姿态模板」 vs 跨人回归模型。

数据来源:
    results/gated_template_subj3_preds.npz  (受试者3, 留一文件交叉验证, stride=1)
    results/wiflow_ax210_new_dual_ampdiff/preds_test.npz (旧回归模型, stride=5)

三面板: 真值(绿) / 同人分类→模板(红) / 跨人回归(蓝)
每个文件完整播放 (不裁剪)。

输出: U:\\可汇报内容\\WiFi姿态_同人个体化方案演示.mp4
"""
import os.path as osp
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
from make_lie_compare_video import (font, draw_skel, BG, GREEN, RED,  # noqa: E402
                                    FG, SUB, YELLOW)

NEW_NPZ = r'D:\WiFi-CSI\results\gated_template_subj3_preds.npz'
OLD_NPZ = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff\preds_test.npz'
OUT = r'D:\WiFi-CSI\results\WiFi姿态_同人个体化方案演示.mp4'

ACT_CN = {
    'stand': '站立', 'bend': '弯腰', 'squat': '蹲下站起', 'sit': '坐下',
    'lie': '躺下', 'left_lift': '左抬手', 'right_lift': '右抬手',
    'both_lift': '抬双手', 'front_walk': '前后走', 'left_and_right_walk': '左右走',
    'left_turn': '左转身', 'right_turn': '右转身',
}

SEGMENTS = ['3stand_1.npz', '3squat_1.npz', '3left_lift_2.npz',
            '3sit_1.npz', '3lie1.npz', '3both_lift_1.npz',
            '3bend_2.npz', '3front_walk1.npz']

BLUE = (120, 160, 255)


def pck_of(pred, truth, mask):
    scale = np.linalg.norm(truth[2] - truth[12])
    dist = np.linalg.norm(pred - truth, axis=-1)
    if scale > 0.05 and mask.any():
        return float((dist[mask] <= 0.2 * scale).mean())
    return 0.0


def main():
    import cv2
    W, H, FPS = 1280, 720, 20
    z = np.load(NEW_NPZ, allow_pickle=True)
    src, fr, Y, M, outP = z['src'], z['frame'], z['Y'], z['M'], z['outP']
    pred_cls, pred_act, acts = z['pred_cls'], z['pred_act'], z['acts']
    cls_prob, act_prob = z['cls_prob'], z['act_prob']

    o = np.load(OLD_NPZ, allow_pickle=True)
    o_src, o_fr, o_pred = o['src'], o['frame'], o['pred']
    old_by_file = {}
    for s in set(o_src.tolist()):
        sel = o_src == s
        ix = np.argsort(o_fr[sel])
        old_by_file[s] = (o_fr[sel][ix], o_pred[sel][ix])

    vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % OUT)

    panel = 250
    px = [70, 505, 940]
    py = 108

    # ---------- 标题卡 ----------
    for k in range(3 * FPS):
        img = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 150), 'WiFi CSI → 人体姿态复原', fill=FG,
               font=font(46, True), anchor='mm')
        d.text((W // 2, 205), '个体化方案：同人「活跃检测 + 动作分类 → 姿态模板」',
               fill=YELLOW, font=font(28), anchor='mm')
        d.line([(160, 245), (W - 160, 245)], fill=(80, 80, 84), width=1)
        d.text((160, 280), '受试者 3 · 留一文件交叉验证（分类器没见过被测试的文件）',
               fill=SUB, font=font(22))
        rows = [
            ('', 'PCK@20', '关节角误差', '动作幅度比 E1'),
            ('新：同人分类→模板', '0.805', '12.95°', '0.47'),
            ('旧：跨人回归模型', '0.796', '19.45°', '0.22'),
            ('猜平均姿态基线', '0.858', '11.08°', '—'),
        ]
        y0 = 340
        xs = [160, 500, 700, 920]
        for r_i, row in enumerate(rows):
            col = SUB if r_i == 0 else (GREEN if r_i == 1 else (BLUE if r_i == 2 else (150, 150, 150)))
            if r_i > 0:
                col = FG
            for j, txt in enumerate(row):
                d.text((xs[j], y0 + r_i * 44), txt, fill=col,
                       font=font(24 if r_i else 20, r_i == 1))
        d.text((160, 560),
               '三面板：真值(绿) / 同人分类→模板(红) / 跨人回归模型(蓝)',
               fill=SUB, font=font(22))
        d.text((160, 600),
               '每个动作完整播放整个文件；右上方显示该文件的分类准确率与逐帧判定',
               fill=SUB, font=font(22))
        d.text((160, 660),
               '注：同人分类仍会判错部分动作（很多片段分类正确率偏低），这是当前状态，非最终效果',
               fill=YELLOW, font=font(20))
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---------- 各动作文件 ----------
    for fh in SEGMENTS:
        sel = np.flatnonzero(src == fh)
        sel = sel[np.argsort(fr[sel])]
        if len(sel) == 0:
            print('  [跳过] %s' % fh)
            continue
        ofr, opred = old_by_file[fh]
        rel_idx = np.searchsorted(ofr, fr[sel])
        rel_idx = np.clip(rel_idx, 0, len(ofr) - 1)
        rl = np.maximum(rel_idx - 1, 0)
        pick = np.where(np.abs(ofr[rl] - fr[sel]) <= np.abs(ofr[rel_idx] - fr[sel]), rl, rel_idx)
        old_pred = opred[pick]

        import re
        mm = re.match(r'^\d([a-z_]+?)(\d?)\.npz$', fh)
        act = mm.group(1).rstrip('_')
        true_act = ACT_CN.get(act, act)
        # 该文件整体分类准确率
        fi = sel[0]
        act_i = int(np.where(acts == act)[0][0])
        # 用整体统计 (在全部窗口里，该文件窗口被分对的占比)
        all_pred_cls = z['pred_cls']
        acc_file = float((all_pred_cls[sel] == act_i).mean())
        ys_file = Y[sel]; ms_file = M[sel]; new_file = outP[sel]; old_file = old_pred
        pck_new_f = float(np.mean([pck_of(new_file[i], ys_file[i], ms_file[i]) for i in range(len(sel))]))
        pck_old_f = float(np.mean([pck_of(old_file[i], ys_file[i], ms_file[i]) for i in range(len(sel))]))
        print('  %-20s frames %3d  分类acc %.2f  PCK 新 %.3f 旧 %.3f'
              % (fh, len(sel), acc_file, pck_new_f, pck_old_f))

        for k, i in enumerate(sel):
            e = int(fr[i])
            t = (e - 19) / FPS
            cl = acts[pred_cls[i]]
            cl_cn = ACT_CN.get(cl, cl)
            img = Image.new('RGB', (W, H), BG)
            d = ImageDraw.Draw(img)
            d.text((30, 20), '受试者3 · %s (%s) · 同人个体化方案演示'
                   % (true_act, fh), fill=FG, font=font(28, True))
            d.text((W - 30, 24), '该文件分类准确率 %.0f%%'
                   % (acc_file * 100), fill=(255, 170, 170), font=font(22), anchor='ra')

            draw_skel(d, Y[i], GREEN, px[0], py, panel)
            draw_skel(d, outP[i], RED, px[1], py, panel)
            draw_skel(d, old_pred[k], BLUE, px[2], py, panel)
            for j, (lab, col) in enumerate([('真值', GREEN),
                                            ('同人分类→模板', RED),
                                            ('跨人回归模型', BLUE)]):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col,
                       font=font(22, True), anchor='mm')

            # 判定信息
            y0 = py + panel + 26
            d.text((px[0], y0), '真值动作：%s' % true_act, fill=FG, font=font(22))
            d.text((px[0], y0 + 34), 't = %.2f s' % t, fill=SUB, font=font(21))

            if pred_act[i]:
                line1 = '判定：活跃 → %s活动模板 (%.0f%%)' % (cl_cn, cls_prob[i] * 100)
            else:
                line1 = '判定：静止 → %s平均模板 (%.0f%%)' % (cl_cn, cls_prob[i] * 100)
            d.text((px[1], y0), line1, fill=FG, font=font(21))
            d.text((px[1], y0 + 34), 'PCK@20 = %.3f' % pck_of(outP[i], Y[i], M[i]),
                   fill=FG, font=font(21))

            d.text((px[2], y0 + 0), '（旧方案：跨人训练，无个体标定）', fill=SUB, font=font(19))
            d.text((px[2], y0 + 34), 'PCK@20 = %.3f' % pck_of(old_pred[k], Y[i], M[i]),
                   fill=FG, font=font(21))

            d.line([(30, H - 96), (W - 30, H - 96)], fill=(70, 70, 74), width=1)
            d.text((30, H - 84),
                   '本文件平均 PCK@20：同人分类→模板 %.3f ｜ 跨人回归 %.3f'
                   % (pck_new_f, pck_old_f), fill=FG, font=font(21))
            d.text((30, H - 50),
                   '注：同一模型未见过该文件；绿=真值，红=新方案输出，蓝=旧方案输出。动作幅度比 E1 全测试集：0.47 vs 0.22',
                   fill=YELLOW, font=font(18))
            vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    vw.release()
    print('\n完成 -> %s' % OUT)


if __name__ == '__main__':
    main()
