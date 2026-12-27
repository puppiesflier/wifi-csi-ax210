"""生成 Setting 1 v4 / v7 演示版视频 (放宽门控阈值, 明确标注演示模式, 非最终指标配置).

与最终版视频的区别:
    v4 演示版: v4b/v6 门控阈值 0.70 -> 0.05; 其余(模板/动作/融合权重 0.95*(0.7v4b+0.3v6)+0.05A)不变
    v7 演示版: 门控改用 v7 自身 df_z 活跃头 (val AUROC 0.78, 高斯平滑 k=31), 阈值 0.70 -> 0.08;
              动作模板/融合权重 (0.6 A路 + 0.4 B路) 同 v7 最终方案;
    lie 文件只保留最长连续门控段, 去掉起身后的二次假峰.
"""
import os.path as osp
import re
import numpy as np
from PIL import Image, ImageDraw
import cv2

import make_setting1_v4_v7_videos as MV

RES = r'D:\WiFi-CSI\results'
ACT_CN = MV.ACT_CN

SEG_V4 = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '1sit_2.npz',
          '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
          '1left_and_right_walk3.npz', '2stand_1.npz']
SEG_V7 = ['1both_lift_2.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
          '1squat_2.npz', '3right_lift_2.npz', '2lie1.npz',
          '1left_and_right_walk3.npz', '2stand_1.npz']


def clean_gate(mask, weight, action, min_len=8):
    """演示模式门控去毛刺: 按连通段清理, 防重复触发.
    - walk 类保留原门控 (步态本身多次摆臂);
    - lie 保留概率质量最大的一段 (长躺姿段);
    - 其他动作丢弃 <min_len 帧碎段, 保留最早的完整激活段 (对应单次动作)。
    """
    m = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return m
    comps = []
    st = int(idx[0]); prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
        else:
            comps.append((st, prev)); st = i; prev = i
    comps.append((st, prev))
    if action in ('left_and_right_walk', 'front_walk'):
        keep = np.zeros_like(m)
        for a, b in comps:
            if b - a + 1 >= 5:
                keep[a:b + 1] = True
        return keep if keep.any() else m
    if action == 'lie':
        def score(c):
            return float(weight[c[0]:c[1] + 1].sum())
        best = max(comps, key=score)
    else:
        valid = [c for c in comps if c[1] - c[0] + 1 >= min_len]
        if valid:
            best = valid[0]
        else:
            best = max(comps, key=lambda c: c[1] - c[0])
    keep = np.zeros_like(m)
    keep[best[0]:best[1] + 1] = True
    return keep


def decode_demo(D, gate_pa, gate_mode, gate_k, agg, tau, thr, rest_mode,
                tpl, rest_tpl, do_clean=True, alpha_override=None):
    f, e, s = D['f'], D['e'], D['s']
    n = len(f)
    P = np.zeros((n, 15, 2), dtype='float32')
    names = np.empty(n, dtype=object)
    active = np.zeros(n, dtype=bool)
    pa_all = np.zeros(n)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        pas = MV.smooth_file(gate_pa[mk], fs, es, gate_k, gauss=(gate_mode == 'gauss'))
        pa_all[mk] = pas
        if ('acts12_%d' % sj) in D:
            acts12 = [str(x) for x in D['acts12_%d' % sj]]
        else:
            acts12 = sorted([str(x) for x in D['acts11_%d' % sj]] + ['stand'])
        si = acts12.index('stand')
        has_p12 = ('p12_%d' % sj) in D
        p12s = MV.smooth_file(D['p12_%d' % sj], fs, es, 21) if has_p12 else None
        has_p11 = ('p11_%d' % sj) in D
        p11s = MV.smooth_file(D['p11_%d' % sj], fs, es, 21) if has_p11 else None
        acts11 = [str(x) for x in D['acts11_%d' % sj]] if has_p11 else []
        codes = np.full(len(mk), si, dtype=int)
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            if agg == 'p12_mean':
                sc = p12s[ii].mean(0); o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
            elif agg == 'p12_paw':
                sc = (p12s[ii] * pas[ii, None]).sum(0)
                sc = sc / max(sc.sum(), 1e-9); o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
            else:
                sc = (p11s[ii] * pas[ii, None]).sum(0)
                sc = sc / max(sc.sum(), 1e-9); o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]
                pred = acts12.index(acts11[int(o[0])])
            if pred == si or margin < tau:
                pred = si
            codes[ii] = pred
        if alpha_override is not None:
            alpha = alpha_override[mk].astype('float32')
        else:
            alpha = (pas > thr).astype('float32')
            if do_clean:
                # 演示模式: 门控去毛刺 (按动作选择主激活段, 避免同一动作重复触发/二次假峰)
                for fh in np.unique(fs):
                    ii = np.flatnonzero(fs == fh)
                    act_name = acts12[int(codes[ii[0]])]
                    keep = clean_gate(alpha[ii] > 0, pas[ii], act_name)
                    alpha[ii] = alpha[ii] * keep
        stand_r = rest_tpl.get((sj, 'stand'), tpl[(sj, 'stand')])
        Tpl_arr = np.stack([stand_r if a == 'stand' else tpl.get((sj, a), stand_r)
                            for a in acts12])
        Rest_arr = []
        for a in acts12:
            if a == 'stand':
                Rest_arr.append(stand_r)
            elif rest_mode == 'action':
                Rest_arr.append(rest_tpl.get((sj, a), stand_r))
            else:
                Rest_arr.append(rest_tpl.get((sj, 'lie'), stand_r) if a == 'lie' else stand_r)
        Rest_arr = np.stack(Rest_arr)
        P[mk] = alpha[:, None, None] * Tpl_arr[codes] + (1 - alpha)[:, None, None] * Rest_arr[codes]
        names[mk] = np.array(acts12, dtype=object)[codes]
        active[mk] = alpha > 0
    return P.astype('float32'), names, active, pa_all


def render_demo(version, work):
    W, H, FPS = 1280, 720, 20
    D4, D6, D7 = work['D4'], work['D6'], work['D7']
    f, e, s = D4['f'], D4['e'], D4['s']
    pa4, pa6, pa7 = MV._pa_full(D4), MV._pa_full(D6), MV._pa_full(D7)
    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    if version == 'v4':
        thr = 0.05; tau4b = 0.05; tau6 = 0.30
        _, n4b, a4b_raw, pas4 = decode_demo(D4, pa4, 'box', 21, 'pa_weight', tau4b, thr,
                                            'lie_only', tpl, rest, do_clean=False)
        _, n6, a6_raw, _ = decode_demo(D6, pa6, 'box', 21, 'pa_weight', tau6, thr,
                                       'action', tpl, rest, do_clean=False)
        # 两路原始门控取并集后统一去毛刺: 取最早完整激活段, 两路模板共用同一主段
        raw = (a4b_raw | a6_raw)
        f_all = D4['f']
        common = np.zeros(len(f_all), dtype=bool)
        for fh in np.unique(f_all):
            ii = np.flatnonzero(f_all == fh)
            act_name = str(n4b[ii[0]])
            common[ii] = clean_gate(raw[ii], pas4[ii], act_name)
        P4b, n4b, a4b, _ = decode_demo(D4, pa4, 'box', 21, 'pa_weight', tau4b, thr,
                                       'lie_only', tpl, rest, do_clean=False,
                                       alpha_override=common)
        P6, n6, a6, _ = decode_demo(D6, pa6, 'box', 21, 'pa_weight', tau6, thr,
                                    'action', tpl, rest, do_clean=False,
                                    alpha_override=common)
        P_main = 0.95 * (0.7 * P4b + 0.3 * P6) + 0.05 * work['PA_full']
        names_A, names_B = n4b, n6
        active_main = a4b
        segs_list = SEG_V4
        out_path = osp.join(RES, 'WiFi姿态_Setting1_v4演示版_放宽门控.mp4')
        title = 'WiFi CSI → 人体姿态复原 · Setting 1 v4 演示版（放宽门控）'
        subtitle = '演示模式：放宽活跃门控阈值（0.70 → %.2f），v4b 回退阈值（0.30 → %.2f），门控只保留主激活段' % (thr, tau4b)
        final_line = '最终评测配置（thr=0.70, tau=0.30）：PCK@20 0.8984   MPJPE 0.0195   活跃角误差 19.46°   E1 0.577   E3 0.546'
        demo_line = '演示配置：门控 thr=%.2f（v4b 主门控去毛刺）；v4b tau=%.2f / v6 tau=%.2f；0.95×(0.70·v4b+0.30·v6)+0.05·A组' % (thr, tau4b, tau6)
        panel_label = 'v4 演示输出'
        footer = '演示模式（放宽门控 thr=%.2f, v4b tau=%.2f）：动作模板/融合权重同 v4 最终方案；仅展示动作形态，非最终指标配置' % (thr, tau4b)
        limit = '注意：演示模式放宽门控并做门控去毛刺（短碎段丢弃、只保留主激活段）；walk 仍为错模板 front_walk'
    else:
        thr = 0.08; tauA = 0.05; tauB = 0.15
        PA, nA, aA, _ = decode_demo(D4, pa7, 'gauss', 31, 'p12_mean', tauA, thr,
                                    'action', tpl, rest, do_clean=True)
        PB, nB, aB, _ = decode_demo(D7, pa7, 'gauss', 31, 'p12_paw', tauB, thr,
                                    'action', tpl, rest, do_clean=False,
                                    alpha_override=aA)
        P_main = 0.6 * PA + 0.4 * PB
        names_A, names_B = nA, nB
        active_main = aA
        segs_list = SEG_V7
        out_path = osp.join(RES, 'WiFi姿态_Setting1_v7演示版_放宽门控.mp4')
        title = 'WiFi CSI → 人体姿态复原 · Setting 1 v7 演示版（放宽门控）'
        subtitle = '演示模式：v7 df_z 活跃头门控阈值 0.70→%.2f，A路回退阈值 0.30→%.2f，门控只保留主激活段' % (thr, tauA)
        final_line = '最终评测配置（v6 门控, thr=0.70）：PCK@20 0.9033   MPJPE 0.0187   活跃角误差 18.65°   E1 0.523   E3 0.491'
        demo_line = '演示配置：门控 thr=%.2f（v7 df_z 活跃头高斯 k=31, 去毛刺）；A路 tau=%.2f / B路 tau=%.2f；0.60×A路+0.40×B路' % (thr, tauA, tauB)
        panel_label = 'v7 演示输出'
        footer = '演示模式（v7 df_z 活跃头门控 thr=%.2f, A路 tau=%.2f）：动作模板/融合同 v7 最终方案；仅展示动作形态，非最终指标配置' % (thr, tauA)
        limit = '注意：演示模式放宽门控并做门控去毛刺（短碎段丢弃、只保留主激活段）；walk 与 3right_lift_2 的 B 路仍为错模板 front_walk'

    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f, e))}
    segs = []
    all_pts = []
    for fh in segs_list:
        path = work['rec_map'][fh]
        z = np.load(path, allow_pickle=True)
        kps, mask = MV.canon(np.asarray(z['kps'], dtype='float32'),
                             np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps)
        es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_m = P_main[idx]; P_a = work['PA_full'][idx]
        Y_seg = kps[es]; M_seg = mask[es]
        pck_m = np.array([MV.pck_frame(P_m[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_a = np.array([MV.pck_frame(P_a[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg_m = float(np.nanmean(pck_m[s5])); avg_a = float(np.nanmean(pck_a[s5]))
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        nmA = '/'.join(sorted(set(str(x) for x in names_A[idx])))
        nmB = '/'.join(sorted(set(str(x) for x in names_B[idx])))
        if version == 'v4':
            pred_txt = ('判定动作：%s' % ACT_CN.get(nmA, nmA)) if nmA == nmB else \
                ('动作判定：v4b=%s / v6=%s' % (ACT_CN.get(nmA, nmA), ACT_CN.get(nmB, nmB)))
        else:
            pred_txt = ('判定动作：%s' % ACT_CN.get(nmA, nmA)) if nmA == nmB else \
                ('动作判定：A路=%s / B路=%s' % (ACT_CN.get(nmA, nmA), ACT_CN.get(nmB, nmB)))
        act_ratio = float(np.mean(active_main[idx]))
        segs.append(dict(fh=fh, subj=int(fh[0]), act_cn=ACT_CN.get(act_en, act_en),
                         es=es, P_m=P_m, P_a=P_a, Y=Y_seg, M=M_seg,
                         pck_m=pck_m, pck_a=pck_a, avg_m=avg_m, avg_a=avg_a,
                         pred_txt=pred_txt, act_ratio=act_ratio))
        all_pts.extend([Y_seg, P_m, P_a])
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 250; px = [70, 505, 940]; py = 108
    pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))
    print('%s demo thr=%.2f bounds x[%.2f,%.2f] y[%.2f,%.2f]' % (
        version, thr, xmin, xmax, ymin, ymax), flush=True)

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
        d.text((W // 2, 340), '三面板：真值（绿）  /  %s（红）  /  A组回归（蓝）' % panel_label,
               fill=MV.FG, font=MV.font(23), anchor='mm')
        d.text((W // 2, 390), '测试集 9 个动作代表文件（按本演示配置挑选可见性较好的文件；共 %d 帧，20 fps 真实时间）'
               % sum(len(x['es']) for x in segs), fill=MV.SUB, font=MV.font(20), anchor='mm')
        d.text((W // 2, 446), '每段显示：真值动作 / 文件级动作判定 / 门控开启帧占比 / 逐帧 PCK / 文件平均 PCK',
               fill=MV.SUB, font=MV.font(20), anchor='mm')
        d.text((W // 2, 540), limit, fill=MV.YELLOW, font=MV.font(19), anchor='mm')
        d.text((W // 2, 610), '注：动作模板/融合权重同最终方案；演示模式放宽门控与回退阈值，并对门控去毛刺（合并短间隙、只保留主激活段）',
               fill=MV.SUB, font=MV.font(17), anchor='mm')
        write_img(img)

    # 逐段播放
    for seg in segs:
        fh = seg['fh']
        print('  %-26s frames %3d  avgPCK %.3f (A %.3f)  gate %.0f%%  %s' % (
            fh, len(seg['es']), seg['avg_m'], seg['avg_a'],
            seg['act_ratio'] * 100, seg['pred_txt']), flush=True)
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
                                            ('A组回归', MV.BLUE)]):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col,
                       font=MV.font(21, True), anchor='mm')
            y0 = py + panel + 24
            d.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=MV.FG, font=MV.font(22, True))
            d.text((px[0], y0 + 36), seg['pred_txt'], fill=MV.FG, font=MV.font(20))
            d.text((px[0], y0 + 70), '门控开启帧占比 %.0f%%（演示阈值 %.2f）' % (
                seg['act_ratio'] * 100, thr), fill=MV.SUB, font=MV.font(19))
            d.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck_m'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[1], y0 + 36), '演示输出：活跃帧→动作模板 / 非活跃→rest 模板',
                   fill=MV.SUB, font=MV.font(17))
            d.text((px[2], y0), '逐帧 PCK@20 = %.3f' % seg['pck_a'][k], fill=MV.FG, font=MV.font(21))
            d.text((px[2], y0 + 36), '对照基线（跨人训练，无个体标定）', fill=MV.SUB, font=MV.font(17))
            d.line([(30, H - 118), (W - 30, H - 118)], fill=(70, 70, 74), width=1)
            d.text((30, H - 102), footer, fill=MV.FG, font=MV.font(18))
            d.text((30, H - 72), limit, fill=MV.YELLOW, font=MV.font(17))
            d.text((30, H - 40), '绿=真值，红=%s（放宽门控 thr=%.2f），蓝=A组回归；本片仅用于展示动作形态'
                   % (panel_label, thr), fill=MV.SUB, font=MV.font(16))
            write_img(img)
        last = img
        for _ in range(7):
            write_img(last)

    # 结束卡
    for _ in range(int(2.2 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 240), 'Setting 1 %s 演示版（放宽门控 thr=%.2f）结束' % (version, thr),
               fill=MV.FG, font=MV.font(34, True), anchor='mm')
        d.text((W // 2, 306), '演示模式 · 非最终指标配置', fill=(255, 150, 150),
               font=MV.font(26, True), anchor='mm')
        d.text((W // 2, 370), final_line, fill=MV.YELLOW, font=MV.font(20), anchor='mm')
        d.text((W // 2, 420), footer, fill=MV.SUB, font=MV.font(18), anchor='mm')
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


def main():
    work = MV.build_work()
    render_demo('v4', work)
    render_demo('v7', work)
    print('ALL DEMO DONE', flush=True)


if __name__ == '__main__':
    main()
