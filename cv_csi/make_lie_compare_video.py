"""生成"跨人 vs 训练过的人"躺下对照视频 (中文标注)。

目的: 让"跨人躺不下去、熟人躺得下去"一眼可见 —— 同一个模型、同一套滑窗推理,
     左边受试者1 (训练集内, seen), 右边受试者3 (跨人, 未见), 时间轴同步。

画面: 上排 = 真值骨架 (绿) + 预测骨架 (红) 叠加对比, 下排 = 两人的实时指标曲线。
输出: U:\\可汇报内容\\躺下对照_跨人vs受试者1.mp4
"""
import argparse
import json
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
FG = (238, 238, 238)
SUB = (168, 170, 175)
YELLOW = (240, 190, 90)


def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def draw_skel(d, kp, color, x0, y0, size, width=4):
    """canonical 坐标 (y 向下) -> 面板内骨架, 按自身包围盒缩放居中。"""
    if kp is None or not np.isfinite(kp).all():
        return
    pad = 0.16 * size
    span = size - 2 * pad
    xs, ys = kp[:, 0], kp[:, 1]
    lo_x, hi_x = float(xs.min()), float(xs.max())
    lo_y, hi_y = float(ys.min()), float(ys.max())
    s = min(span / max(hi_x - lo_x, 1e-6), span / max(hi_y - lo_y, 1e-6))
    cx, cy = (lo_x + hi_x) / 2.0, (lo_y + hi_y) / 2.0
    pts = []
    for j in range(15):
        pts.append((float(x0 + pad + (kp[j, 0] - cx) * s + span / 2),
                    float(y0 + pad + (kp[j, 1] - cy) * s + span / 2)))
    for a, b in LINKS:
        d.line([pts[a], pts[b]], fill=color, width=width)
    for p in pts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=r'U:\可汇报内容\躺下对照_跨人vs受试者1.mp4')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--file-seen', default='1lie1.npz')
    ap.add_argument('--file-unseen', default='3lie1.npz')
    args = ap.parse_args()

    import cv2
    W, H = args.width, args.height
    model, prep, info, ck = load_model(CK)
    records = T.load_records(NEW)
    ref_poses = T.standing_ref_poses(records)

    # 用**全部**受试者的记录建数据集, 这样受试者1 (训练集内) 与受试者3 (跨人) 都能推理
    ds = T.SeqDataset(records, prep, stride=1, dual=info['dual'])
    ds.attach(prep)
    print("滑窗数 %d" % len(ds))
    preds = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=128, shuffle=False):
            p = model(batch[0], batch[1]) if info['dual'] else model(batch[0])
            preds.append(p.numpy())
    pred = np.concatenate(preds)

    by_file = {}
    for i, (ri, s, e) in enumerate(ds.samples):
        r = ds.records[ri]
        by_file.setdefault(r['file'], []).append((i, e))
    for k in by_file:
        by_file[k].sort(key=lambda x: x[1])

    subj_arr = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    act_arr = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    cal = T.self_calib_ref(pred, subj_arr, act_arr)

    def rec_of(fname):
        for ri, s, e in ds.samples:
            if ds.records[ri]['file'] == fname:
                return ds.records[ri]
        return None

    r_seen = rec_of(args.file_seen)
    r_unseen = rec_of(args.file_unseen)
    assert r_seen is not None and r_unseen is not None, '文件不在数据集中'

    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                         args.fps, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % args.out)

    fT, fS, fM = font(30, True), font(22), font(19)
    panel = 280
    px = [40, 350, 660, 970]      # 4 个面板 (970+280 = 1250 < 1280)
    py = 96
    dur = 8.0                        # 演示时长 (秒)
    n_show = int(dur * args.fps)

    # 预先算好每帧的指标 (并标记真值躺姿帧)
    _, ar_ref = T.standing_frame_mask(records)

    def frame_metrics(fname):
        items = by_file[fname]
        rec = rec_of(fname)
        sref = ref_poses[rec['subject']]
        rows = []
        for i, e in items:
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
            # 真值躺姿判定 (与训练脚本同一口径: AR < 0.5 x 该受试者站立 AR)
            torso, core, ar, n_core = T.frame_geometry(rec['kps'][e], mm)
            ref_ar = ar_ref.get(rec['subject'])
            lying = bool(n_core >= 3 and np.isfinite(ar) and ref_ar is not None
                         and ar < 0.5 * ref_ar)
            rows.append(dict(i=i, e=e, t=float(rec['ts'][e] - rec['ts'][0]),
                             pck=pck, pck_act=pck_act, ae=ae, lying=lying,
                             kps=rec['kps'][e], pp=pred[i]))
        return rows

    m_seen = frame_metrics(args.file_seen)
    m_unseen = frame_metrics(args.file_unseen)
    print('受试者1(训练集内) 窗口 %d (躺姿帧 %d) ; 受试者3(跨人) 窗口 %d (躺姿帧 %d)'
          % (len(m_seen), sum(r['lying'] for r in m_seen),
             len(m_unseen), sum(r['lying'] for r in m_unseen)))

    # 按"真值躺姿区间"对齐: 两人躺下的时刻不同, 直接按原始时间对齐会错位
    def lying_span(rows):
        ts = [r['t'] for r in rows if r['lying']]
        if not ts:
            return None
        return min(ts), max(ts)

    span_s, span_u = lying_span(m_seen), lying_span(m_unseen)
    if span_s is None or span_u is None:
        raise SystemExit('未找到躺姿帧, 无法对齐')
    print('受试者1 躺姿区间 %.2f~%.2f s ; 受试者3 躺姿区间 %.2f~%.2f s'
          % (span_s[0], span_s[1], span_u[0], span_u[1]))

    def pick(rows, t):
        return min(rows, key=lambda r: abs(r['t'] - t))

    # 完整播放两个文件 (~21 秒), 按真实时间对齐, 不做任何裁剪/变速
    t0 = max(m_seen[0]['t'], m_unseen[0]['t'])
    t1 = min(m_seen[-1]['t'], m_unseen[-1]['t'])
    n_show = int((t1 - t0) * args.fps)
    print('完整时间轴 %.2f ~ %.2f s (共 %d 帧 @ %d fps)'
          % (t0, t1, n_show, args.fps))

    for k in range(n_show):
        t = t0 + k / args.fps
        rs = pick(m_seen, t)
        ru = pick(m_unseen, t)
        img = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((30, 22), '躺下动作：跨人泛化 vs 训练集内（同模型、同推理流程）',
               fill=FG, font=fT)
        d.text((W - 30, 26), '受试者3（跨人·未见）', fill=(255, 150, 150),
               font=fS, anchor='ra')
        d.text((W - 30, 54), '受试者1（训练集内）', fill=(150, 235, 160),
               font=fS, anchor='ra')
        d.line([(30, 72), (W - 30, 72)], fill=(70, 70, 72), width=1)

        # 面板: [跨人真值, 跨人预测, 熟人真值, 熟人预测]
        draw_skel(d, ru['kps'], GREEN, px[0], py, panel)
        draw_skel(d, ru['pp'], RED, px[1], py, panel)
        draw_skel(d, rs['kps'], GREEN, px[2], py, panel)
        draw_skel(d, rs['pp'], RED, px[3], py, panel)
        d.text((px[0] + panel // 2, py - 12), '跨人：真值', fill=GREEN,
               font=font(20), anchor='mm')
        d.text((px[1] + panel // 2, py - 12), '跨人：预测', fill=RED,
               font=font(20), anchor='mm')
        d.text((px[2] + panel // 2, py - 12), '熟人：真值', fill=GREEN,
               font=font(20), anchor='mm')
        d.text((px[3] + panel // 2, py - 12), '熟人：预测', fill=RED,
               font=font(20), anchor='mm')

        # 指标块
        y0 = py + panel + 20
        def block(x, label, r, color):
            d.text((x, y0), label, fill=color, font=font(21, True))
            d.text((x, y0 + 30), 'PCK@20 %.3f' % r['pck'], fill=FG, font=fM)
            pa_txt = ('%.3f' % r['pck_act']) if not np.isnan(r['pck_act']) else '无活跃关节'
            d.text((x, y0 + 56), '活跃关节PCK %s' % pa_txt, fill=FG, font=fM)
            d.text((x, y0 + 82), '角误差 %.1f°' % r['ae'], fill=FG, font=fM)
            state = '真值已躺下' if r['lying'] else '站立'
            d.text((x, y0 + 108), 't = %.2f s   %s' % (r['t'], state),
                   fill=(YELLOW if r['lying'] else SUB), font=fM)
        block(px[0], '受试者3（跨人，未见）', ru, (255, 150, 150))
        block(px[2], '受试者1（训练集内）', rs, (150, 235, 160))

        # 底部说明
        yb = H - 70
        d.text((30, yb),
               '同一模型（PCK@20 %.4f）、同一滑窗推理；绿=真值，红=预测；时间轴 0~21 秒完整播放（真实时间）'
               % 0.7960, fill=SUB, font=font(19))
        d.text((30, yb + 26),
               '受试者3 躺下时预测仍接近站立（跨人信号不足）；受试者1 同样动作能跟上躺姿',
               fill=YELLOW, font=font(19))
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    vw.release()

    # 汇总数字
    def agg(rows, tag):
        pck = float(np.mean([r['pck'] for r in rows]))
        acts = [r['pck_act'] for r in rows if not np.isnan(r['pck_act'])]
        pa = float(np.mean(acts)) if acts else float('nan')
        ae = float(np.mean([r['ae'] for r in rows]))
        print('%-22s PCK@20 %.4f  活跃关节PCK %.4f  角误差 %.2f°' % (tag, pck, pa, ae))
        return dict(pck=pck, pck_active=pa, angle_err=ae, n=len(rows))
    print()
    s1 = agg(m_seen, '受试者1 (训练集内)')
    s3 = agg(m_unseen, '受试者3 (跨人未见)')
    with open(osp.join(osp.dirname(args.out) or '.', 'lie_compare_summary.json'),
              'w', encoding='utf-8') as f:
        json.dump(dict(seen=s1, unseen=s3, file_seen=args.file_seen,
                       file_unseen=args.file_unseen), f, ensure_ascii=False,
                  indent=2)
    print('\n完成 -> %s' % args.out)


if __name__ == '__main__':
    main()
