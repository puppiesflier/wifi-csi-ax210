"""生成汇报用演示视频 (带中文标注): 多动作串联的三联骨架 + 实时指标 + CSI 波形。

为什么单独写一个:
    make_video_ax210.py 用 cv2.Hershey 字体, 不支持中文; 老师要看的是"能看懂"的演示,
    这里用 PIL 渲染中文标题/动作名/指标, 并把多个动作串成一段连贯的演示片。

内容:
    每个动作片段 -> 三联 (真值绿 / 预测红 / 自校准预测蓝)
    底部: 实时 PCK@20 + 活跃关节 PCK + 关节角误差 + CSI 幅度波形
    开头: 标题卡 (任务/数据/模型/关键指标)

用法:
    python make_demo_video.py --out 'U:\\可汇报内容\\WiFlow_姿态复原演示.mp4'
"""
import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
from make_video_ax210 import load_model, LINKS   # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
CK = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'
FONT = r'C:\Windows\Fonts\msyh.ttc'
FONT_B = r'C:\Windows\Fonts\msyhbd.ttc'

BG = (24, 23, 22)
GREEN = (70, 200, 80)
RED = (70, 70, 230)
BLUE = (230, 150, 50)
FG = (238, 238, 238)
SUB = (168, 170, 175)
WAVE = (150, 190, 235)

# 演示片段: (文件, 动作中文, 片段起始秒, 时长秒)
# 每个动作片段都**完整播放整个文件** (从第 1 帧到最后一帧), 不裁剪
SEGMENTS = [
    ('3stand_1.npz', '静止站立'),
    ('3bend_2.npz', '弯腰'),
    ('3squat_1.npz', '蹲下站起'),
    ('3sit_1.npz', '坐下'),
    ('3lie1.npz', '躺下'),
    ('3left_lift_2.npz', '左抬手'),
    ('3both_lift_1.npz', '抬起双手'),
    ('3front_walk1.npz', '前后走动'),
]


def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def draw_skel(d, kp, color, x0, y0, size):
    """canonical 坐标 (y 向下) -> 面板内的骨架。"""
    if kp is None or not np.isfinite(kp).all():
        return
    pad = 0.16 * size
    span = size - 2 * pad
    xs = kp[:, 0]
    ys = kp[:, 1]
    lo_x, hi_x = float(xs.min()), float(xs.max())
    lo_y, hi_y = float(ys.min()), float(ys.max())
    sx = span / max(hi_x - lo_x, 1e-6)
    sy = span / max(hi_y - lo_y, 1e-6)
    s = min(sx, sy)
    cx = (lo_x + hi_x) / 2.0
    cy = (lo_y + hi_y) / 2.0
    pts = []
    for j in range(15):
        px = x0 + pad + (kp[j, 0] - cx) * s + span / 2
        py = y0 + pad + (kp[j, 1] - cy) * s + span / 2
        pts.append((float(px), float(py)))
    for a, b in LINKS:
        d.line([pts[a], pts[b]], fill=color, width=4)
    for p in pts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=color)


def bar(d, x0, y0, w, h, frac, color):
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(62, 60, 58))
    fw = int(w * max(0.0, min(1.0, frac)))
    if fw > 0:
        d.rectangle([x0, y0, x0 + fw, y0 + h], fill=color)


def title_card(d, w, h, model_info, metrics):
    d.rectangle([0, 0, w, h], fill=BG)
    d.text((w // 2, 90), 'WiFlow: WiFi CSI → 人体姿态复原', fill=FG,
           font=font(46, True), anchor='mm')
    d.text((w // 2, 158), '2 张 AX210 接收 + 外部激励 · 192 维 · 20 fps · 15 关键点',
           fill=SUB, font=font(24), anchor='mm')
    y = 240
    for k, v in [('数据', '3 位受试者重采 108 条（12 类动作齐全）'),
                 ('模型', '双分支 amp+diff + 动作辅助头（native）'),
                 ('测试集', '受试者3（模型训练时未见）'),
                 ('PCK@20', '%.4f   （猜平均姿态基线 %.4f）'
                  % (metrics['pck'], metrics['pck_base'])),
                 ('MPJPE', '%.4f   （基线 %.4f）'
                  % (metrics['mpjpe'], metrics['mpjpe_base'])),
                 ('关节角误差', '%.1f°   （基线 %.1f°）'
                  % (metrics['ang'], metrics['ang_base']))]:
        d.text((150, y), k, fill=SUB, font=font(24))
        d.text((420, y), v, fill=FG, font=font(24))
        y += 52
    d.text((w // 2, h - 90),
           '演示：每个动作连续滑动窗口（1 秒 / 20 帧）逐窗前向，左真值 / 中预测 / 右自校准预测',
           fill=SUB, font=font(22), anchor='mm')
    d.text((w // 2, h - 50), '下方为实时 PCK@20、活跃关节 PCK、关节角误差与 CSI 幅度波形',
           fill=SUB, font=font(22), anchor='mm')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=r'U:\可汇报内容\WiFlow_姿态复原演示.mp4')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    args = ap.parse_args()

    import cv2
    W, H = args.width, args.height
    model, prep, info, ck = load_model(CK)
    records = T.load_records(NEW)
    _, _, test_recs = T.split_cross_subject(records)
    ref_poses = T.standing_ref_poses(records)

    ds = T.SeqDataset(test_recs, prep, stride=1, dual=info['dual'])
    ds.attach(prep)
    print("滑窗数 %d" % len(ds))
    preds = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=128, shuffle=False):
            p = model(batch[0], batch[1]) if info['dual'] else model(batch[0])
            preds.append(p.numpy())
    pred = np.concatenate(preds)

    # 文件 -> 窗索引
    files = {}
    for i, (ri, s, e) in enumerate(ds.samples):
        r = ds.records[ri]
        files.setdefault(r['file'], []).append((i, e))
    for k in files:
        files[k].sort(key=lambda x: x[1])

    subj_arr = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    act_arr = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    cal = T.self_calib_ref(pred, subj_arr, act_arr)
    base_cal = cal.get(3)

    # 汇总指标 (用于标题卡)
    with open(osp.join(CK, 'metrics.json'), encoding='utf-8') as f:
        import json
        mj = json.load(f)
    metrics = dict(pck=mj['test_overall']['pck20'],
                   mpjpe=mj['test_overall']['mpjpe'],
                   ang=mj['test_pose_semantics']['angle_err_all'],
                   pck_base=mj['test_mean_pose_baseline']['pck20'],
                   mpjpe_base=mj['test_mean_pose_baseline']['mpjpe'],
                   ang_base=mj['test_pose_semantics']['angle_err_base_all'])

    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                         args.fps, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % args.out)

    fT, fS, fL, fM = font(30, True), font(22), font(21), font(19)
    panel = 360
    px = [60, 460, 860]
    py = 78

    # ---- 标题卡 (2 秒) ----
    img = Image.new('RGB', (W, H), BG)
    title_card(ImageDraw.Draw(img), W, H, info, metrics)
    for _ in range(args.fps * 2):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    print('  -> 标题卡')

    # ---- 各动作片段 (完整播放整个文件) ----
    for fname, act_cn in SEGMENTS:
        items = files.get(fname)
        if not items:
            print('  [跳过] %s 不在测试集' % fname)
            continue
        rec = None
        for ri, s, e in ds.samples:
            if ds.records[ri]['file'] == fname:
                rec = ds.records[ri]
                break
        sref = ref_poses[3]
        csi = np.abs(rec['csi'][:, :48]).mean(1)
        print('  -> %s (%s) %d 窗 / 完整 %.1f s'
              % (fname, act_cn, len(items), float(rec['ts'][-1] - rec['ts'][0])))
        for i, e in items:
            img = Image.new('RGB', (W, H), BG)
            d = ImageDraw.Draw(img)
            d.text((30, 24), 'WiFlow: WiFi CSI → 人体姿态复原', fill=FG, font=fT)
            d.text((W - 30, 26), '受试者3（未见）· %s' % act_cn, fill=(255, 210, 120),
                   font=fS, anchor='ra')
            d.text((W - 30, 54), '文件 %s' % fname.replace('.npz', ''),
                   fill=SUB, font=font(17), anchor='ra')
            d.line([(30, 74), (W - 30, 74)], fill=(70, 70, 72), width=1)

            draw_skel(d, rec['kps'][e], GREEN, px[0], py, panel)
            draw_skel(d, pred[i], RED, px[1], py, panel)
            if base_cal is not None:
                draw_skel(d, pred[i] - (base_cal - sref), BLUE, px[2], py, panel)
            d.text((px[0] + panel // 2, py - 12), '真值', fill=GREEN,
                   font=fL, anchor='mm')
            d.text((px[1] + panel // 2, py - 12), '模型预测', fill=RED,
                   font=fL, anchor='mm')
            d.text((px[2] + panel // 2, py - 12), '预测（自校准后）', fill=BLUE,
                   font=fL, anchor='mm')

            # 实时指标
            dist = np.linalg.norm(pred[i] - rec['kps'][e], axis=-1)
            mm = rec['label_mask'][e]
            scale = np.linalg.norm(rec['kps'][e][2] - rec['kps'][e][12], axis=-1)
            pck = float((dist[mm] <= .2 * scale).mean()) if mm.any() and scale > .05 else 0.0
            dT = np.linalg.norm(rec['kps'][e] - sref, axis=-1)
            act_j = (dT > .2 * .218) & mm
            pck_act = (float((dist[act_j] <= .2 * .218).mean())
                       if act_j.any() else float('nan'))
            pa, pok = T.joint_angles(pred[i][None], mm[None])
            ta, tok = T.joint_angles(rec['kps'][e][None], mm[None])
            ae, _ = T.angle_error(pa, pok, ta, tok)

            y0 = py + panel + 26
            d.text((30, y0), 'PCK@20', fill=SUB, font=fM)
            bar(d, 130, y0 + 2, 420, 16, pck, GREEN)
            d.text((562, y0), '%.3f' % pck, fill=FG, font=fM)
            d.text((660, y0), '活跃关节 PCK', fill=SUB, font=fM)
            bar(d, 790, y0 + 2, 300, 16,
                0 if np.isnan(pck_act) else pck_act, RED)
            if np.isnan(pck_act):
                d.text((1100, y0), '本帧无活跃关节', fill=SUB, font=font(17))
            else:
                d.text((1100, y0), '%.3f' % pck_act, fill=FG, font=fM)
            d.text((30, y0 + 34), '关节角误差 %.1f°   |   时刻 t = %.2f s'
                   % (ae, float(rec['ts'][e] - rec['ts'][0])), fill=FG, font=fM)

            # CSI 波形
            y1 = H - 78
            seg = csi[max(0, e - 260):e + 1]
            if len(seg) > 1:
                lo, hi = float(seg.min()), float(seg.max())
                rng = max(hi - lo, 1e-6)
                xs = np.linspace(30, W - 30, len(seg))
                ys = [y1 - (float(v) - lo) / rng * 46 for v in seg]
                d.line(list(zip(xs.tolist(), ys)), fill=WAVE, width=2)
            d.text((30, y1 + 14), 'CSI 幅度（链路 0，200 帧窗口）', fill=SUB,
                   font=font(17))
            d.text((W - 30, y1 + 14),
                   '说明：动作发生时预测偏离幅度偏小（输出收缩），是当前主要局限',
                   fill=(200, 170, 120), font=font(17), anchor='ra')

            vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    vw.release()
    print('\n完成 -> %s' % args.out)


if __name__ == '__main__':
    main()
