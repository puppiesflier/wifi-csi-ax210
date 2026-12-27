"""分别生成 Setting 1 v4 / v7 最终方案的演示视频 (test 集 9 动作代表文件, 20fps).

三面板: 真值(绿) / 本方案输出(红) / A组回归(蓝)
v4 输出: 0.95*(0.7*v4b + 0.3*v6) + 0.05*A组回归 (val 选 w=0.3, λ=0.05)
v7 输出: 0.6*v4-p12路径 + 0.4*v7-p12路径 (val 选 w=0.40, λ=0)
均按全 stride-1 窗口重建, 并在 sel5 帧上与已保存最终预测对齐校验.

输出:
    D:\\WiFi-CSI\\results\\WiFi姿态_Setting1_v4最终方案演示.mp4
    D:\\WiFi-CSI\\results\\WiFi姿态_Setting1_v7最终方案演示.mp4
"""
import os
import os.path as osp
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
FONT = r'C:\Windows\Fonts\msyh.ttc'
FONT_B = r'C:\Windows\Fonts\msyhbd.ttc'

BG = (24, 23, 22)
GREEN = (70, 200, 80)
RED = (70, 70, 230)
BLUE = (120, 160, 255)
FG = (238, 238, 238)
SUB = (168, 170, 175)
YELLOW = (240, 190, 90)

ACT_CN = {
    'stand': '站立', 'bend': '弯腰', 'squat': '蹲下站起', 'sit': '坐下',
    'lie': '躺下', 'left_lift': '左抬手', 'right_lift': '右抬手',
    'both_lift': '抬双手', 'front_walk': '前后走', 'left_and_right_walk': '左右走',
    'left_turn': '左转身', 'right_turn': '右转身',
}
LINKS = [(0, 1), (1, 8), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
         (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14)]

SEGMENTS = ['1both_lift_1.npz', '1left_lift_2.npz', '1left_turn_3.npz', '3sit_1.npz',
            '3squat_3.npz', '3right_lift_2.npz', '2lie1.npz',
            '1left_and_right_walk3.npz', '2stand_1.npz']


from functools import lru_cache


@lru_cache(maxsize=None)
def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def load_dict(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        s, a = k.split(':', 1)
        out[(int(s), a)] = z[k].astype('float32')
    return out


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def canon(y, vis):
    mask = (vis >= 0.5) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)
    torso = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (torso > .05)
    scale = np.where(anchors, .218 / np.maximum(torso, .05), 1.0).astype('float32')
    norm = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return norm, mask & anchors[:, None]


def smooth_file(prob, fs, es, k, gauss=False):
    prob = np.asarray(prob, dtype='float64')
    was1 = prob.ndim == 1
    if was1:
        prob = prob[:, None]
    out = np.empty_like(prob)
    half = k // 2
    if gauss:
        sigma = max(k / 4.0, 1e-6)
        xs = np.arange(-half, half + 1)
        w = np.exp(-0.5 * (xs / sigma) ** 2)
    for fh in np.unique(fs):
        ii = np.flatnonzero(fs == fh)
        oo = ii[np.argsort(es[ii])]
        p = prob[oo]
        n = len(p)
        o = np.empty_like(p)
        if gauss:
            for i in range(n):
                lo = max(0, i - half); hi = min(n, i + half + 1)
                ww = w[lo - i + half:hi - i + half]
                o[i] = (p[lo:hi] * ww[:, None]).sum(0) / ww.sum()
        else:
            cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
            for i in range(n):
                lo = max(0, i - half); hi = min(n, i + half + 1)
                o[i] = (cs[hi] - cs[lo]) / (hi - lo)
        out[oo] = o
    return out[:, 0] if was1 else out


def decode_full(D, gate_pa, gate_mode, gate_k, agg, tau, thr, rest_mode,
                tpl, rest_tpl):
    """按 V4B/v7_dec 规则解码全部窗口. 返回 P, file_names, active, pas."""
    f, e, s = D['f'], D['e'], D['s']
    n = len(f)
    P = np.zeros((n, 15, 2), dtype='float32')
    names = np.empty(n, dtype=object)
    active = np.zeros(n, dtype=bool)
    pa_all = np.zeros(n, dtype='float64')
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        pas = smooth_file(gate_pa[mk], fs, es, gate_k, gauss=(gate_mode == 'gauss'))
        pa_all[mk] = pas
        if ('acts12_%d' % sj) in D:
            acts12 = [str(x) for x in D['acts12_%d' % sj]]
        else:
            acts12 = sorted([str(x) for x in D['acts11_%d' % sj]] + ['stand'])
        si = acts12.index('stand')
        has_p12 = ('p12_%d' % sj) in D
        p12s = smooth_file(D['p12_%d' % sj], fs, es, 21) if has_p12 else None
        has_p11 = ('p11_%d' % sj) in D
        p11s = smooth_file(D['p11_%d' % sj], fs, es, 21) if has_p11 else None
        acts11 = [str(x) for x in D['acts11_%d' % sj]] if has_p11 else []
        codes = np.full(len(mk), si, dtype=int)
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            if agg == 'p12_mean':
                sc = p12s[ii].mean(0)
                o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
            elif agg == 'p12_paw':
                sc = (p12s[ii] * pas[ii, None]).sum(0)
                sc = sc / max(sc.sum(), 1e-9)
                o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]; pred = int(o[0])
            elif agg == 'pa_weight':
                sc = (p11s[ii] * pas[ii, None]).sum(0)
                sc = sc / max(sc.sum(), 1e-9)
                o = np.argsort(sc)[::-1]
                margin = sc[o[0]] - sc[o[1]]
                pred = acts12.index(acts11[int(o[0])])
            else:
                raise ValueError(agg)
            if pred == si or margin < tau:
                pred = si
            codes[ii] = pred
        stand_r = rest_tpl.get((sj, 'stand'), tpl[(sj, 'stand')])
        Tpl_arr = np.stack([stand_r if a == 'stand' else tpl.get((sj, a), stand_r)
                            for a in acts12])
        Rest_arr = []
        for a in acts12:
            if a == 'stand':
                Rest_arr.append(stand_r)
            elif rest_mode == 'action':
                Rest_arr.append(rest_tpl.get((sj, a), stand_r))
            else:  # lie_only
                Rest_arr.append(rest_tpl.get((sj, 'lie'), stand_r) if a == 'lie' else stand_r)
        Rest_arr = np.stack(Rest_arr)
        alpha = (pas > thr).astype('float32')
        P[mk] = alpha[:, None, None] * Tpl_arr[codes] + (1 - alpha)[:, None, None] * Rest_arr[codes]
        names[mk] = np.array(acts12, dtype=object)[codes]
        active[mk] = alpha > 0
    return P.astype('float32'), names, active, pa_all


def file_index_map(D):
    return {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(D['f'], D['e']))}


def a_interp_for_file(a_by_file, fh, es):
    """A 组回归预测只在 sel5 帧给出, 按帧线性插值到全部 es."""
    fr, pr = a_by_file[fh]
    out = np.empty((len(es), 15, 2), dtype='float32')
    for j in range(15):
        for c in range(2):
            out[:, j, c] = np.interp(es, fr, pr[:, j, c])
    return out


def pck_frame(pred, truth, mask):
    scale = float(np.linalg.norm(truth[2] - truth[12]))
    if scale <= 0.05 or not mask.any():
        return float('nan')
    dist = np.linalg.norm(pred - truth, axis=-1)
    return float((dist[mask] <= 0.2 * scale).mean())


def draw_skel_fixed(d, kp, color, x0, y0, panel, cx, cy, scale, width=4):
    if kp is None or not np.isfinite(kp).all():
        return
    pts = []
    half = panel / 2.0
    for j in range(15):
        pts.append((float(x0 + half + (kp[j, 0] - cx) * scale),
                    float(y0 + half + (kp[j, 1] - cy) * scale)))
    for a, b in LINKS:
        d.line([pts[a], pts[b]], fill=color, width=width)
    for p in pts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=color)


def build_work():
    rec_map = {}
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not osp.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith('.npz'):
                rec_map[fn] = osp.join(d, fn)
    D4 = load_probs(osp.join(RES, 'setting1_v4_test_probs.npz'))
    D6 = load_probs(osp.join(RES, 'setting1_v6_test_probs.npz'))
    D7 = load_probs(osp.join(RES, 'setting1_v7_test_probs.npz'))
    for D in (D6, D7):
        assert (D['f'] == D4['f']).all() and (D['e'] == D4['e']).all() \
            and (D['s'] == D4['s']).all(), '概率文件窗口顺序不一致'
    tpl = load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
    pa_v6_full = np.zeros(len(D4['f']))
    for sj in (1, 2, 3):
        mk = np.flatnonzero(D4['s'] == sj)
        pa_v6_full[mk] = D6['pa_%d' % sj]
    # ---- v4 路径 (v4b + v6), 与 v4 最终融合参数一致 ----
    cfg4b = dict(agg='pa_weight', k=21, thr=0.7, tau=0.3, rest='lie_only')
    Pv4b, n4b, act4b, _ = decode_full(
        D4, D4['pa_1'] if False else _pa_full(D4), 'box', cfg4b['k'],
        cfg4b['agg'], cfg4b['tau'], cfg4b['thr'], cfg4b['rest'], tpl, rest)
    Pv6, n6, act6, _ = decode_full(
        D6, _pa_full(D6), 'box', 21, 'pa_weight', 0.3, 0.7, 'action', tpl, rest)
    # A 组回归插值到全部窗口
    a_np = np.load(osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'),
                   allow_pickle=True)
    a_by = {}
    for s_i, fr_i, pr_i in zip(a_np['src'], a_np['frame'], a_np['pred']):
        a_by.setdefault(str(s_i), []).append((int(fr_i), pr_i))
    a_by = {k: (np.array([x[0] for x in sorted(v, key=lambda z: z[0])]),
                np.stack([x[1] for x in sorted(v, key=lambda z: z[0])]).astype('float32'))
            for k, v in a_by.items()}
    PA_full = np.zeros((len(D4['f']), 15, 2), dtype='float32')
    f4, e4 = D4['f'], D4['e']
    for fh in np.unique(f4):
        ii = np.flatnonzero(f4 == fh)
        oo = ii[np.argsort(e4[ii])]
        PA_full[oo] = a_interp_for_file(a_by, str(fh), e4[oo].astype(int))
    Pv4_final = 0.95 * (0.7 * Pv4b + 0.3 * Pv6) + 0.05 * PA_full
    # ---- v7 路径 (v4-p12 解码 + v7-p12 解码), 与 v7 最终参数一致 ----
    PA_path, nA, actA, _ = decode_full(
        D4, pa_v6_full, 'box', 21, 'p12_mean', 0.3, 0.7, 'action', tpl, rest)
    PB_path, nB, actB, _ = decode_full(
        D7, pa_v6_full, 'gauss', 31, 'p12_paw', 0.15, 0.7, 'action', tpl, rest)
    Pv7_final = 0.6 * PA_path + 0.4 * PB_path
    # 对齐校验
    z4 = np.load(osp.join(RES, 'setting1_v4_final_preds.npz'), allow_pickle=True)
    z7 = np.load(osp.join(RES, 'setting1_v7_final_preds.npz'), allow_pickle=True)
    sel = (e4 % 5 == 4)
    for nm, P, z in (('v4', Pv4_final, z4), ('v7', Pv7_final, z7)):
        assert (f4[sel] == z['f']).all() and (e4[sel] == z['e']).all(), nm
        diff = float(np.abs(P[sel] - z['P']).max())
        print('%s full-frame rebuild vs saved sel5 P max diff = %.6f' % (nm, diff), flush=True)
        assert diff < 1e-4, nm
    return dict(D4=D4, D6=D6, D7=D7, f4=f4, e4=e4, PA_full=PA_full,
                Pv4=Pv4_final, Pv7=Pv7_final, PA_path=PA_path, PB_path=PB_path,
                n4b=n4b, n6=n6, nA=nA, nB=nB, act4b=act4b, act6=act6,
                actA=actA, actB=actB, rec_map=rec_map)


def _pa_full(D):
    s = D['s']
    out = np.zeros(len(D['f']), dtype='float64')
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk):
            out[mk] = D['pa_%d' % sj]
    return out


def name_of(names, idx_list):
    vals = sorted(set(str(names[i]) for i in idx_list))
    return '/'.join(vals)


def render_video(version, work):
    W, H, FPS = 1280, 720, 20
    D = work['D4']
    f4, e4 = work['f4'], work['e4']
    idx_map = {(str(ff), int(ee)): i for i, (ff, ee) in enumerate(zip(f4, e4))}
    if version == 'v4':
        P_main, names_main = work['Pv4'], work['n4b']
        out_path = osp.join(RES, 'WiFi姿态_Setting1_v4最终方案演示.mp4')
        title = 'WiFi CSI → 人体姿态复原 · Setting 1 v4 最终方案演示'
        subtitle = '同人核心帧模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 文件相对特征集成 + A 组回归融合'
        metrics = 'PCK@20 0.8984   MPJPE 0.0195   活跃角误差 19.46°   全部角误差 7.20°   E1 0.577   E3 0.546'
        cfgline = 'val 选 w=0.30（v4b+v6），λ=0.05（A组回归）；test 653 窗（17 文件）'
        panel_label = 'v4 最终输出'
        footer = 'v4 最终：核心帧标签/模板 + rest 模板 + 低置信度回退 + v6 集成（w=0.30）+ A 组 λ=0.05'
        limit = '已知局限：walk 仍易误判为 front_walk / right_turn；部分文件活跃门控偏保守（E3 0.546）'
        f0 = f4
    else:
        P_main, names_main = work['Pv7'], work['nA']
        out_path = osp.join(RES, 'WiFi姿态_Setting1_v7最终方案演示.mp4')
        title = 'WiFi CSI → 人体姿态复原 · Setting 1 v7 最终方案演示'
        subtitle = 'df_z 相对特征活跃头 + 全窗 12 类 p12 动作共识 + 低置信度回退 + 双路解码融合'
        metrics = 'PCK@20 0.9033   MPJPE 0.0187   活跃角误差 18.65°   全部角误差 6.38°   E1 0.523   E3 0.491'
        cfgline = 'val 选 w=0.40（v4-p12 解码 / v7-p12 解码），λ=0；活跃头 val AUROC 0.670→0.780'
        panel_label = 'v7 最终输出'
        footer = 'v7 最终：df_z 活跃头（高斯平滑）+ 全窗 p12 动作共识 + 双路模板解码融合（w=0.40）'
        limit = '已知局限：walk 两份测试文件仍被判为 front_walk / right_turn；E1/E3 受保守门控影响略降'
        f0 = f4

    # 预先构建每段完整帧数据 + 计算统一骨架坐标范围
    segs = []
    all_pts = []
    for fh in SEGMENTS:
        path = work['rec_map'][fh]
        z = np.load(path, allow_pickle=True)
        kps, mask = canon(np.asarray(z['kps'], dtype='float32'),
                          np.asarray(z['vis'], dtype='float32'))
        Tn = len(kps)
        es = np.arange(19, Tn)
        idx = np.array([idx_map[(fh, int(ee))] for ee in es])
        P_m = P_main[idx]
        P_a = work['PA_full'][idx]
        Y_seg = kps[es]
        M_seg = mask[es]
        pck_m = np.array([pck_frame(P_m[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        pck_a = np.array([pck_frame(P_a[i], Y_seg[i], M_seg[i]) for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg_m = float(np.nanmean(pck_m[s5]))
        avg_a = float(np.nanmean(pck_a[s5]))
        act = fh[fh.find(next(c for c in fh if c.isalpha())):]
        mm = re.match(r'^(\d?)([a-z_]+?)(\d?)\.npz$', fh)
        act_en = mm.group(2).rstrip('_') if mm else ''
        subj = int(fh[0])
        nm_main = name_of(names_main, idx)
        if version == 'v4':
            nm_other = name_of(work['n6'], idx)
            pred_txt = ('判定动作：%s' % ACT_CN.get(nm_main, nm_main)) if nm_main == nm_other else \
                ('动作判定：v4b=%s / v6=%s' % (ACT_CN.get(nm_main, nm_main),
                                             ACT_CN.get(nm_other, nm_other)))
        else:
            nm_other = name_of(work['nB'], idx)
            pred_txt = ('判定动作：%s' % ACT_CN.get(nm_main, nm_main)) if nm_other == nm_main else \
                ('动作判定：A路=%s / B路=%s' % (ACT_CN.get(nm_main, nm_main),
                                             ACT_CN.get(nm_other, nm_other)))
        act_ratio = float(np.mean(work['act4b' if version == 'v4' else 'actA'][idx]))
        segs.append(dict(fh=fh, act_cn=ACT_CN.get(act_en, act_en), subj=subj,
                         es=es, P_m=P_m, P_a=P_a, Y=Y_seg, M=M_seg,
                         pck_m=pck_m, pck_a=pck_a, avg_m=avg_m, avg_a=avg_a,
                         pred_txt=pred_txt, act_ratio=act_ratio))
        all_pts.extend([Y_seg, P_m, P_a])
    allp = np.concatenate([x.reshape(-1, 2) for x in all_pts], 0)
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 250
    px = [70, 505, 940]
    py = 108
    pad = 12
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))
    print('%s bounds x[%.2f,%.2f] y[%.2f,%.2f] scale %.1f' % (
        version, xmin, xmax, ymin, ymax, scale), flush=True)

    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # ---------------- 标题卡 3.5s ----------------
    for _ in range(int(3.5 * FPS)):
        img = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 92), title, fill=FG, font=font(38, True), anchor='mm')
        d.text((W // 2, 150), subtitle, fill=YELLOW, font=font(21), anchor='mm')
        d.line([(90, 180), (W - 90, 180)], fill=(80, 80, 84), width=1)
        d.text((W // 2, 220), metrics, fill=FG, font=font(24, True), anchor='mm')
        d.text((W // 2, 262), cfgline, fill=SUB, font=font(20), anchor='mm')
        d.text((W // 2, 330), '三面板：真值（绿）  /  %s（红）  /  A组回归（蓝）' % panel_label,
               fill=FG, font=font(23), anchor='mm')
        d.text((W // 2, 380), '测试集 9 个动作代表文件（共 %d 帧，20 fps 真实时间完整播放）'
               % sum(len(s['es']) for s in segs), fill=SUB, font=font(20), anchor='mm')
        d.text((W // 2, 440), '每段显示：真值动作 / 文件级动作判定 / 逐帧 PCK@20 / 文件平均 PCK',
               fill=SUB, font=font(20), anchor='mm')
        d.text((W // 2, 540), limit, fill=YELLOW, font=font(20), anchor='mm')
        d.text((W // 2, 596), '注：参数与融合权重均由验证集（val 16 文件）选择，测试集仅报告；'
               '骨架坐标按统一尺度绘制，可直接比较姿态幅度', fill=SUB, font=font(17), anchor='mm')
        write_img(img)

    # ---------------- 逐段播放 ----------------
    for seg in segs:
        fh = seg['fh']
        print('  %-26s frames %3d  avgPCK %.3f (A %.3f)  %s' % (
            fh, len(seg['es']), seg['avg_m'], seg['avg_a'], seg['pred_txt']), flush=True)
        nfr = len(seg['es'])
        for k in range(nfr):
            img = Image.new('RGB', (W, H), BG)
            d = ImageDraw.Draw(img)
            d.text((30, 20), '受试者%d · %s · %s' % (
                seg['subj'], seg['act_cn'], fh.replace('.npz', '')),
                fill=FG, font=font(27, True))
            d.text((W - 30, 22), '文件平均 PCK@20：%s %.3f  |  A组回归 %.3f' % (
                'v4' if version == 'v4' else 'v7', seg['avg_m'], seg['avg_a']),
                fill=(255, 170, 170), font=font(21), anchor='ra')
            d.text((W - 30, 52), 't = %.2f s / %.1f s' % (k / FPS, nfr / FPS),
                   fill=SUB, font=font(19), anchor='ra')
            draw_skel_fixed(d, seg['Y'][k], GREEN, px[0], py, panel, cx, cy, scale)
            draw_skel_fixed(d, seg['P_m'][k], RED, px[1], py, panel, cx, cy, scale)
            draw_skel_fixed(d, seg['P_a'][k], BLUE, px[2], py, panel, cx, cy, scale)
            for j, (lab, col) in enumerate([('真值', GREEN),
                                            (panel_label, RED),
                                            ('A组回归', BLUE)]):
                d.text((px[j] + panel // 2, py - 14), lab, fill=col,
                       font=font(21, True), anchor='mm')
            y0 = py + panel + 24
            d.text((px[0], y0), '真值动作：%s' % seg['act_cn'], fill=FG, font=font(22, True))
            d.text((px[0], y0 + 36), seg['pred_txt'], fill=FG, font=font(20))
            d.text((px[0], y0 + 70), '门控开启帧占比 %.0f%%' % (seg['act_ratio'] * 100),
                   fill=SUB, font=font(19))
            pm = seg['pck_m'][k]; pa = seg['pck_a'][k]
            d.text((px[1], y0), '逐帧 PCK@20 = %.3f' % pm, fill=FG, font=font(21))
            d.text((px[1], y0 + 36), '输出：活跃帧→核心模板 / 非活跃→rest模板',
                   fill=SUB, font=font(17))
            d.text((px[2], y0), '逐帧 PCK@20 = %.3f' % pa, fill=FG, font=font(21))
            d.text((px[2], y0 + 36), '对照基线（跨人训练，无个体标定）', fill=SUB, font=font(17))
            d.line([(30, H - 112), (W - 30, H - 112)], fill=(70, 70, 74), width=1)
            d.text((30, H - 98), footer, fill=FG, font=font(19))
            d.text((30, H - 66), limit, fill=YELLOW, font=font(18))
            d.text((30, H - 36), '绿=真值，红=%s，蓝=A组回归；文件平均 PCK 由测试口径 (e%%5==4) 计算'
                   % panel_label, fill=SUB, font=font(16))
            write_img(img)
        # 段间短暂停留 0.35s
        last = img
        for _ in range(7):
            write_img(last)

    # ---------------- 结束卡 ----------------
    for _ in range(int(2.0 * FPS)):
        img = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 250), 'Setting 1 %s 最终方案演示结束' % version,
               fill=FG, font=font(36, True), anchor='mm')
        d.text((W // 2, 312), metrics, fill=YELLOW, font=font(23), anchor='mm')
        d.text((W // 2, 376), footer, fill=SUB, font=font(20), anchor='mm')
        write_img(img)
    vw.release()
    print('saved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


def main():
    work = build_work()
    render_video('v4', work)
    render_video('v7', work)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
