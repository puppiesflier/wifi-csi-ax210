"""把 AX210 姿态复原模型做成"连续预测"视频。

演示的是**真实推理流程**: 逐个滑动窗口 (20 帧 = 1 秒 @20fps) 向前,
每个窗口独立前向一次, 把预测骨架画出来 —— 不是把预存的 preds 拼成动画。

输出 (每个动作一段 mp4):
    左边  真值骨架 (绿)
    右边  模型预测骨架 (红)
    底部  实时指标条 (PCK@20 / 活跃关节 PCK / 关节角误差) + CSI 波形

另出一张"对比图": 真值 vs 预测 vs 预测(自校准) 三联骨架。

用法:
    python make_video_ax210.py <结果目录> --out U:\\WiFi-Vedio [--fps 20]
"""
import argparse
import os
import os.path as osp
import sys

import cv2
import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import train_wiflow_pose_ax210 as T   # noqa: E402

LINKS = [(0, 1), (1, 8),
         (1, 2), (2, 3), (3, 4),
         (1, 5), (5, 6), (6, 7),
         (8, 9), (8, 12),
         (9, 10), (10, 11),
         (12, 13), (13, 14)]
KP_CN = ['鼻', '颈', '右肩', '右肘', '右腕', '左肩', '左肘', '左腕',
         '髋', '右髋', '右膝', '右踝', '左髋', '左膝', '左踝']

GREEN = (60, 190, 60)      # BGR: 真值
RED = (60, 60, 220)        # BGR: 预测
BLUE = (220, 140, 40)      # BGR: 自校准
BG = (28, 26, 24)
FG = (235, 235, 235)

# cv2 的 Hershey 字体不支持中文, 动作名用英文 (中文在文档/图例里给)
ACTION_EN = {
    "bend": "bend", "both_lift": "both-arms-up", "front_walk": "front-walk",
    "left_and_right_walk": "side-walk", "left_lift": "left-arm-up",
    "left_turn": "turn-left", "lie": "lie-down", "right_lift": "right-arm-up",
    "right_turn": "turn-right", "sit": "sit-down", "squat": "squat",
    "stand": "stand-still",
}


def put_text(img, text, org, scale=0.5, color=FG, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def draw_skel(img, kp, color, ox, oy, size, alpha=1.0):
    """把 canonical 坐标的骨架画到 img 的 (ox, oy, size) 区域。"""
    if kp is None or not np.isfinite(kp).all():
        return
    pts = []
    for j in range(15):
        x = ox + int(kp[j, 0] * size)
        # canonical 坐标沿用相机图像坐标系 (y 向下: 鼻 y≈0.02, 踝 y≈0.56),
        # 与 cv2 的像素坐标系方向一致, 不能再做 1-y 翻转
        y = oy + int(kp[j, 1] * size)
        pts.append((x, y))
    for a, b in LINKS:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)


def bar(img, x0, y0, w, h, frac, color):
    """底部指标条。"""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (60, 58, 56), -1)
    fw = int(w * max(0.0, min(1.0, frac)))
    if fw > 0:
        cv2.rectangle(img, (x0, y0), (x0 + fw, y0 + h), color, -1)


def load_model(result_dir):
    import torch
    ck = torch.load(osp.join(result_dir, 'best_pose_model.pth'),
                    map_location='cpu', weights_only=False)
    prep = ck['preprocessing']
    state = ck['state_dict']
    dual = any(k.startswith('branch_amp.') for k in state)
    arch = 'native' if any(k.startswith('branch_amp.cnn') or
                            k.startswith('cnn.') for k in state) else 'adapter'
    in_dim = int(np.asarray(prep['csi_mean']).shape[0])
    diff_dim = int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]) \
        if 'prep_diff' in prep else in_dim
    if dual:
        model = T.DualBranchPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim, diff_dim=diff_dim,
            with_motion_head=any(k.startswith('motion_head.') for k in state),
            arch=arch,
            with_delta_head=any(k.startswith('delta_head.') for k in state))
    elif arch == 'native':
        model = T.AX210Encoder(in_dim=in_dim, dropout=0.3)
    else:
        model = T.AX210WiFlowPoseModel(
            dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
            in_dim=in_dim)
    missing, _ = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if k not in ('mean_pose', 'backbone_const')]
    if bad:
        raise RuntimeError('缺少权重: %s' % bad[:5])
    model.eval()
    return model, prep, dict(dual=dual, arch=arch), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('result_dir')
    ap.add_argument('--out', default=r'U:\WiFi-Vedio')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--size', type=int, default=380, help='骨架画布边长')
    ap.add_argument('--actions', default='', help='逗号分隔的动作, 空=全部')
    ap.add_argument('--files', default='', help='逗号分隔的受试者编号, 如 3')
    ap.add_argument('--data', default=T.DATA, help='数据目录 (默认 tata)')
    ap.add_argument('--split', default='cross', choices=['cross', 'file'],
                    help='测试集划分: cross=受试者3; file=官方同口径 70/15/15 测试文件')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    records = T.load_records(args.data)
    if args.split == 'file':
        _, _, test_recs = T.split_file_level(records, seed=42)
    else:
        # 最优模型 (x_dual_ampdiff) 是 cross 划分训的: train=受试1, val=受试2, test=受试3
        _, _, test_recs = T.split_cross_subject(records)
    ref_poses = T.standing_ref_poses(records)

    model, prep, info, ck = load_model(args.result_dir)
    print("模型: %s  arch=%s  dual=%s  feat=%s  best_ep=%s"
          % (osp.basename(args.result_dir), info['arch'], info['dual'],
             prep.get('feat'), ck.get('best_epoch')))

    # ---- 建立测试集的滑窗 (stride=1, 做连续演示) ----
    ds = T.SeqDataset(test_recs, prep, stride=1, dual=info['dual'])
    ds.attach(prep)
    samples = ds.samples
    print("滑窗数 (stride=1): %d" % len(samples))

    # ---- 一次性前向全部窗口 (等价于逐窗流式推理) ----
    import torch
    from torch.utils.data import DataLoader
    preds = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=128, shuffle=False):
            if info['dual']:
                xa, xd = batch[0], batch[1]
                p = model(xa, xd)
            else:
                p = model(batch[0])
            preds.append(p.numpy())
    pred = np.concatenate(preds)
    print("预测完成: %s" % (pred.shape,))

    # 按文件分组
    files = {}
    for i, (ri, s, e) in enumerate(samples):
        r = ds.records[ri]
        files.setdefault((r['subject'], r['action'], r['file']), []).append((i, e))
    for k in files:
        files[k].sort(key=lambda x: x[1])

    want_act = set(a.strip() for a in args.actions.split(',') if a.strip())
    want_subj = set(s.strip() for s in args.files.split(',') if s.strip())

    # 自校准原点 (用该受试者 stand 文件的模型输出)
    cal = T.self_calib_ref(pred, np.array([ds.records[ri]['subject']
                                            for ri, _, _ in samples]),
                           np.array([ds.records[ri]['action']
                                     for ri, _, _ in samples]))

    made = []
    for (subj, act, fname), items in sorted(files.items()):
        if want_act and act not in want_act:
            continue
        if want_subj and str(subj) not in want_subj:
            continue
        idxs = [i for i, _ in items]
        ends = [e for _, e in items]
        rec = ds.records[[ri for ri, _, _ in samples][idxs[0]]]

        out_path = osp.join(args.out, "AX210_%s_%s.mp4" % (act, fname.replace('.npz', '')))
        size = args.size
        W, H = size * 3 + 80, size + 160
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                             args.fps, (W, H))
        if not vw.isOpened():
            raise SystemExit('无法创建 %s (缺 mp4v 编码器?)' % out_path)

        # 该文件的站立参考 (真值) 与自校准原点
        sref = ref_poses[int(subj)]
        base_cal = cal.get(int(subj))
        # csi 波形 (第一链路的幅度)
        csi = rec['csi'][:, :48]
        amp = np.abs(csi).mean(1)

        for k, (i, e) in enumerate(items):
            img = np.full((H, W, 3), BG, np.uint8)
            # 三联: 真值 / 原始预测 / 自校准后预测
            draw_skel(img, rec['kps'][e], GREEN, 20, 45, size)
            draw_skel(img, pred[i], RED, size + 40, 45, size)
            if base_cal is not None:
                draw_skel(img, pred[i] - (base_cal - sref), BLUE,
                          size * 2 + 60, 45, size)
            put_text(img, 'Ground Truth', (20, 32), 0.6, GREEN, 2)
            put_text(img, 'Prediction', (size + 40, 32), 0.6, RED, 2)
            put_text(img, 'Prediction (self-calibrated)', (size * 2 + 60, 32),
                     0.6, BLUE, 2)

            # 实时指标
            dist = np.linalg.norm(pred[i] - rec['kps'][e], axis=-1)
            mm = rec['label_mask'][e]
            scale = np.linalg.norm(rec['kps'][e][2] - rec['kps'][e][12], axis=-1)
            pck = float((dist[mm] <= .2 * scale).mean()) if mm.any() and scale > .05 else 0.0
            dT = np.linalg.norm(rec['kps'][e] - sref, axis=-1)
            act_j = (dT > .2 * .218) & mm
            pck_act = float((dist[act_j] <= .2 * .218).mean()) if act_j.any() else float('nan')
            pa, pok = T.joint_angles(pred[i][None], mm[None])
            ta, tok = T.joint_angles(rec['kps'][e][None], mm[None])
            ae, _ = T.angle_error(pa, pok, ta, tok)

            tsec = float(rec['ts'][e] - rec['ts'][0])
            put_text(img, 'Subj %d  |  %s  |  %s  |  t = %.2f s'
                     % (subj, ACTION_EN.get(act, act), fname.replace('.npz', ''),
                        tsec), (20, H - 122), 0.55)
            # 指标条
            bar(img, 20, H - 108, W - 40, 11, pck, GREEN)
            put_text(img, 'PCK@20 = %.3f' % pck, (24, H - 92), 0.48, FG, 1)
            bar(img, 20, H - 80, W - 40, 11,
                0 if np.isnan(pck_act) else pck_act, RED)
            put_text(img, 'active-joint PCK = %.3f      angle error = %.1f deg'
                     % (pck_act if not np.isnan(pck_act) else -1, ae),
                     (24, H - 64), 0.48, FG, 1)
            # CSI 波形
            x0, x1 = 20, W - 20
            y0 = H - 46
            seg = amp[max(0, e - 200):e + 1]
            if len(seg) > 1:
                lo, hi = seg.min(), seg.max()
                rng = max(hi - lo, 1e-6)
                xs = np.linspace(x0, x1, len(seg)).astype(int)
                ys = (y0 - (seg - lo) / rng * 26).astype(int)
                for a in range(len(xs) - 1):
                    cv2.line(img, (xs[a], ys[a]), (xs[a + 1], ys[a + 1]),
                             (120, 160, 220), 1, cv2.LINE_AA)
            put_text(img, 'CSI amplitude (link 0)', (x0, y0 + 14), 0.42,
                     (150, 170, 200), 1)
            vw.write(img)
        vw.release()
        made.append(out_path)
        print("  -> %s  (%d 帧)" % (osp.basename(out_path), len(items)))

    print("\n共生成 %d 段视频 -> %s" % (len(made), args.out))


if __name__ == '__main__':
    main()
