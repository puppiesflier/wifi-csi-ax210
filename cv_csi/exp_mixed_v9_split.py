"""混合数据 new_tata+tata (196 文件) 按官方同口径 70/15/15 划分 (seed 42: 137/29/30),
训练 v9 分类模板路线 (train+val 166 文件), 在 30 个 test 文件上评估并生成预测视频 (全帧).

- 训练: v4 p12 (无权重 12 类), v8 p12 (类别均衡), v9 pooled p12, v6 pa (core 二分类), 3 seeds.
- 评估 (最终配置 thr=0.70): MV.decode_full 两路径 0.10/0.90, τ4=0.30 / τ9=0.15, gate v6 pa box21 > 0.70.
- 视频 (演示门控 thr=0.08, 高斯 k=31): 真值(绿) / 混合 v9 预测(蓝); 全帧 stride-1.
输出: results/mixed_v9_split_results.json, mixed_v9_split_test_preds.npz,
      WiFi姿态_混合数据_v9_30文件测试集_预测视频.mp4
"""
import json
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import make_setting1_v4_v7_videos as MV  # noqa: E402
import exp_test_session_v9 as V9S        # noqa: E402

MIXED = r'D:\WiFi-CSI\cv_csi\mixed_data'
RES = r'D:\WiFi-CSI\results'
ACT_CN = MV.ACT_CN
W, H, FPS = 1280, 720, 20


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    t0 = time.time()
    recs_all = T.load_records(MIXED)
    REF = T.standing_ref_poses(recs_all); M.REF = REF
    train, val, test = T.split_file_level(recs_all, seed=42)
    print('mixed 196 划分: train %d / val %d / test %d 文件' % (
        len(set(r['file'] for r in train)), len(set(r['file'] for r in val)),
        len(set(r['file'] for r in test))), flush=True)
    classes = sorted(set(r['action'] for r in recs_all))
    c2i = {a: i for i, a in enumerate(classes)}
    tr = train + val

    TR = []
    for r in tr:
        b = V9S.base20(r['csi'])
        cm = V4.core_mask(r['kps'], REF[r['subject']], r['action'])
        es = np.arange(19, len(r['csi']))
        TR.append(dict(subject=r['subject'], action=r['action'], file=r['file'],
                       base=b, v6=V9S.v6_feats(b), core=cm[es].astype(np.float32),
                       y=np.full(len(b), c2i[r['action']])))
    print('训练特征完成 %.1fs (%d 文件)' % (time.time() - t0, len(tr)), flush=True)

    models = {}
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        B = np.concatenate([it['base'] for it in rs], 0)
        V6 = np.concatenate([it['v6'] for it in rs], 0)
        y = np.concatenate([it['y'] for it in rs], 0)
        core = np.concatenate([it['core'] for it in rs], 0)
        mu4 = B.mean(0); sd4 = np.maximum(B.std(0), 1e-6)
        Bn = ((B - mu4) / sd4).astype('float32')
        clf_v4 = [V9S.fit_ce(Bn, y, len(classes), np.ones(len(y), dtype='float32'), s_) for s_ in V9S.SEEDS]
        ccnt = np.bincount(y, minlength=len(classes)).astype('float64')
        swc = (1.0 / np.maximum(ccnt[y], 1.0)).astype('float32'); swc /= swc.mean()
        clf_v8 = [V9S.fit_ce(Bn, y, len(classes), swc, s_) for s_ in V9S.SEEDS]
        mu6 = V6.mean(0); sd6 = np.maximum(V6.std(0), 1e-6)
        V6n = ((V6 - mu6) / sd6).astype('float32')
        clf_pa = [V2.fit_mlp(V6n, core.astype(int), 2, seed=s_, epochs=V9S.EPOCHS,
                             hidden=V9S.HID, dropout=V9S.DROP) for s_ in V9S.SEEDS]
        models[sj] = dict(mu4=mu4, sd4=sd4, mu6=mu6, sd6=sd6, v4=clf_v4, v8=clf_v8, pa=clf_pa)
        print('subj%d 训练完成 (win %d, core %.2f) %.1fs' % (
            sj, len(B), float(core.mean()), time.time() - t0), flush=True)
    Xp, yp = [], []
    for sj in (1, 2, 3):
        rs = [it for it in TR if it['subject'] == sj]
        mu, sd = models[sj]['mu4'], models[sj]['sd4']
        for it in rs:
            Xp.append(((it['base'] - mu) / sd).astype('float32')); yp.append(it['y'])
    Xp = np.concatenate(Xp, 0); yp = np.concatenate(yp, 0)
    ccnt = np.bincount(yp, minlength=len(classes)).astype('float64')
    swp = (1.0 / np.maximum(ccnt[yp], 1.0)).astype('float32'); swp /= swp.mean()
    clf_pool = [V9S.fit_ce(Xp, yp, len(classes), swp, s_) for s_ in V9S.SEEDS]
    print('pooled 训练完成 (win %d) %.1fs' % (len(Xp), time.time() - t0), flush=True)

    # ---------- 测试集 (30 文件, stride 1 全帧窗口) 预测 ----------
    fs, es_, ss, ys_, ms_, acts_, fnames = [], [], [], [], [], [], []
    pv4_list, pv9_list, pa_list = [], [], []
    for r in test:
        sj = r['subject']
        B = V9S.base20(r['csi']); V6 = V9S.v6_feats(B)
        mm = models[sj]
        n4 = ((B - mm['mu4']) / mm['sd4']).astype('float32')
        n6 = ((V6 - mm['mu6']) / mm['sd6']).astype('float32')
        p_v4 = V9S.softmax_of(mm['v4'], n4)
        p_v8 = V9S.softmax_of(mm['v8'], n4)
        p_pool = V9S.softmax_of(clf_pool, n4)
        p_v9 = (0.5 * p_v8 + 0.5 * p_pool).astype('float32')
        with torch.no_grad():
            pa6 = np.mean([torch.softmax(c(torch.from_numpy(n6)), 1).numpy()[:, 1]
                           for c in mm['pa']], 0).astype('float32')
        es = np.arange(19, len(r['csi']))
        n = len(es)
        fs.append(np.array([r['file']] * n, dtype=object)); es_.append(es)
        ss.append(np.full(n, sj)); ys_.append(r['kps'][es]); ms_.append(r['label_mask'][es])
        acts_.append(np.array([r['action']] * n, dtype=object))
        pv4_list.append(p_v4); pv9_list.append(p_v9); pa_list.append(pa6)
    f_arr = np.concatenate(fs); e_arr = np.concatenate(es_); s_arr = np.concatenate(ss)
    Y = np.concatenate(ys_, 0).astype('float32'); Mm = np.concatenate(ms_, 0)
    A = np.concatenate(acts_); pv4 = np.concatenate(pv4_list, 0); pv9 = np.concatenate(pv9_list, 0)
    pa6 = np.concatenate(pa_list, 0)
    print('测试集 %d 文件, %d 窗口 (stride 1), 预测完成 %.1fs' % (
        len(set(f_arr.tolist())), len(f_arr), time.time() - t0), flush=True)

    tpl = MV.load_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
    rest = MV.load_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))

    def make_D(p12):
        D = dict(f=f_arr, e=e_arr, s=s_arr)
        for sj in (1, 2, 3):
            mk = s_arr == sj
            D['p12_%d' % sj] = p12[mk].astype('float32')
            D['acts12_%d' % sj] = np.array(classes)
        return D

    D4 = make_D(pv4); D9 = make_D(pv9)
    # 最终配置 (thr=0.70)
    P4, _, _, _ = MV.decode_full(D4, pa6, 'box', 21, 'p12_mean', 0.30, 0.70, 'action', tpl, rest)
    P9, n9, a9, pa_s = MV.decode_full(D9, pa6, 'box', 21, 'p12_mean', 0.15, 0.70, 'action', tpl, rest)
    P_fin = (0.10 * P4 + 0.90 * P9).astype('float32')
    n9 = np.array([str(x) for x in n9])
    sel = (e_arr % 5 == 4)
    m_fin = M.eval_combined(P_fin[sel], Y[sel], Mm[sel], s_arr[sel], REF)
    print('\n===== 混合 v9 · 30 文件测试集（最终配置 thr=0.70, sel5 窗口 %d）=====' % int(sel.sum()), flush=True)
    print('  总体: PCK %.4f  MPE %.4f  角A %5.2f  角All %5.2f  E1 %.3f  E3 %.3f' % (
        m_fin['pck'], m_fin['mpjpe'], m_fin['ang'], m_fin['ang_all'], m_fin['e1'], m_fin['e3']), flush=True)
    # 文件级判定
    f_list = sorted(set(f_arr.tolist()))
    ok = 0; errs = []; per_file = {}
    for fh in f_list:
        mk = f_arr == fh
        true_a = str(A[mk][0]); pred_a = n9[mk][0]
        m_ = M.eval_combined(P_fin[mk & sel], Y[mk & sel], Mm[mk & sel], s_arr[mk & sel], REF)
        good = (pred_a == true_a)
        ok += int(good)
        if not good:
            errs.append('%s: %s -> %s' % (fh, true_a, pred_a))
        per_file[fh] = dict(true=true_a, pred=pred_a, pck=m_['pck'], gate=float(a9[mk].mean()))
        print('  %-30s %s  %-16s -> %-16s PCK %.3f gate %.0f%%' % (
            fh, 'OK ' if good else 'ERR', true_a, pred_a, m_['pck'], float(a9[mk].mean()) * 100), flush=True)
    print('文件级动作判定: %d/%d 正确' % (ok, len(f_list)), flush=True)
    if errs:
        print('错判: ' + '; '.join(errs), flush=True)

    out = dict(metrics=m_fin, file_ok='%d/%d' % (ok, len(f_list)), errs=errs, per_file=per_file,
               n_files=len(f_list), n_windows_sel5=int(sel.sum()))
    with open(osp.join(RES, 'mixed_v9_split_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    np.savez_compressed(osp.join(RES, 'mixed_v9_split_test_probs.npz'),
                        f=f_arr.astype(str), e=e_arr, s=s_arr, p12_v4=pv4, p12_v9=pv9, pa_v6=pa6,
                        Y=Y, mask=Mm, action=A.astype(str), classes=np.array(classes))

    # ---------- 演示门控全帧解码 (thr=0.08, gauss k=31) 用于视频 ----------
    P4d, _, _, _ = MV.decode_full(D4, pa6, 'gauss', 31, 'p12_mean', 0.30, 0.08, 'action', tpl, rest)
    P9d, n9d, a9d, _ = MV.decode_full(D9, pa6, 'gauss', 31, 'p12_mean', 0.15, 0.08, 'action', tpl, rest)
    P_demo = (0.10 * P4d + 0.90 * P9d).astype('float32')
    n9d = np.array([str(x) for x in n9d])
    m_demo = M.eval_combined(P_demo[sel], Y[sel], Mm[sel], s_arr[sel], REF)
    print('\n演示门控 (thr=0.08, gauss31) sel5: PCK %.4f  MPE %.4f  E1 %.3f' % (
        m_demo['pck'], m_demo['mpjpe'], m_demo['e1']), flush=True)

    # ---------- 视频 ----------
    segs = []
    for fh in f_list:
        mk = np.flatnonzero(f_arr == fh)
        es = e_arr[mk]
        P = P_demo[mk]; Ys = Y[mk]; Ms = Mm[mk]
        pck = np.array([MV.pck_frame(P[i], Ys[i], Ms[i]) if np.isfinite(P[i]).all() else np.nan
                        for i in range(len(es))])
        s5 = (es % 5 == 4)
        avg = float(np.nanmean(pck[s5]))
        true_a = str(A[mk][0]); pred_a = str(n9d[mk][0])
        segs.append(dict(fh=fh, subj=int(fh[0]), true_cn=ACT_CN.get(true_a, true_a),
                         pred_cn=ACT_CN.get(pred_a, pred_a), es=es, P=P, Y=Ys, M=Ms,
                         pck=pck, avg=avg, ok=(true_a == pred_a), gate=float(a9d[mk].mean()),
                         alpha=np.asarray(a9d[mk])))
    allp = np.concatenate([x.reshape(-1, 2) for sg in segs for x in (sg['Y'], sg['P'])], 0)
    allp = allp[np.isfinite(allp).all(1)]
    xmin, xmax = float(np.quantile(allp[:, 0], 0.001)), float(np.quantile(allp[:, 0], 0.999))
    ymin, ymax = float(np.quantile(allp[:, 1], 0.001)), float(np.quantile(allp[:, 1], 0.999))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    panel = 300; px = [180, 770]; py = 120; pad = 14
    scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                (panel - 2 * pad) / max(ymax - ymin, 1e-6))
    out_path = osp.join(RES, 'WiFi姿态_混合数据_v9_30文件测试集_预测视频.mp4')
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit('无法创建 %s' % out_path)

    def write_img(img):
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    # 标题卡
    for _ in range(int(5.5 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 48), '混合数据（new_tata + tata）v9 · 30 文件测试集预测视频', fill=MV.FG,
               font=MV.font(30, True), anchor='mm')
        d.text((W // 2, 92), '196 文件按官方同口径 70/15/15 划分（seed 42）：train 137 / val 29 / test 30；v9 用 train+val 166 文件训练',
               fill=MV.YELLOW, font=MV.font(18), anchor='mm')
        d.line([(70, 118), (W - 70, 118)], fill=(80, 80, 84), width=1)
        lines = [
            ('v9 最终配置（thr=0.70）30 文件 test（%d 个 sel5 窗）：' % int(sel.sum()), MV.FG, True),
            ('  PCK@20 %.4f  MPJPE %.4f  活跃角 %.2f°  全部角 %.2f°  E1 %.3f  E3 %.3f  文件级判定 %d/%d' % (
                m_fin['pck'], m_fin['mpjpe'], m_fin['ang'], m_fin['ang_all'], m_fin['e1'], m_fin['e3'], ok, len(f_list)),
             MV.GREEN, True),
            ('', MV.SUB, False),
            ('注意：本片为展示动作形态，门控使用演示模式（thr=0.70→0.08，高斯 k=31），逐帧/平均 PCK 按演示口径；', (255, 150, 150), False),
            ('     最终指标以上行 thr=0.70 配置为准。', (255, 150, 150), False),
            ('', MV.SUB, False),
            ('面板：真值（绿） / 混合 v9 预测（蓝）；每帧显示逐帧 PCK、门控开/关；底部为门控开启时间条', MV.SUB, False),
        ]
        y = 152
        for txt, col, bold in lines:
            d.text((80, y), txt, fill=col, font=MV.font(19 if bold else 17, bold))
            y += 38 if bold else 32
        write_img(img)

    # 逐文件
    for seg in segs:
        nfr = len(seg['es']); last = None
        for k in range(nfr):
            img = Image.new('RGB', (W, H), MV.BG)
            dr = ImageDraw.Draw(img)
            dr.text((28, 16), '混合数据 v9 测试集 · 受试者%d · %s · %s   t=%.1fs/%.1fs' % (
                seg['subj'], seg['true_cn'], seg['fh'], k / FPS, nfr / FPS), fill=MV.FG, font=MV.font(22, True))
            dr.text((W - 28, 16), '模板面板：演示门控 0.70→0.08（非最终指标配置）',
                    fill=(255, 150, 150), font=MV.font(15), anchor='ra')
            dr.text((W - 28, 40), '文件平均 PCK@20(演示口径) %.3f   |   判定：%s（%s）' % (
                seg['avg'], seg['pred_cn'], '正确' if seg['ok'] else '误判'),
                fill=MV.GREEN if seg['ok'] else MV.YELLOW, font=MV.font(16), anchor='ra')
            MV.draw_skel_fixed(dr, seg['Y'][k], MV.GREEN, px[0], py, panel, cx, cy, scale, width=4)
            MV.draw_skel_fixed(dr, seg['P'][k], MV.RED, px[1], py, panel, cx, cy, scale, width=4)
            dr.text((px[0] + panel // 2, py - 16), '真值（相机姿态）', fill=MV.GREEN, font=MV.font(22, True), anchor='mm')
            dr.text((px[1] + panel // 2, py - 16), '混合 v9 预测（模板）', fill=MV.RED, font=MV.font(22, True), anchor='mm')
            y0 = py + panel + 26
            dr.text((px[0], y0), '真值动作：%s' % seg['true_cn'], fill=MV.FG, font=MV.font(22, True))
            dr.text((px[0], y0 + 36), '原始姿态标注（用于评估）', fill=MV.SUB, font=MV.font(17))
            dr.text((px[1], y0), '逐帧 PCK@20 = %.3f' % seg['pck'][k], fill=MV.FG, font=MV.font(22, True))
            am = seg['alpha'][k] > 0.5
            dr.text((px[1], y0 + 36), '门控：%s（%s）' % ('开 → 动作模板' if am else '关 → 静息模板', seg['pred_cn']),
                    fill=MV.RED if am else MV.SUB, font=MV.font(17))
            ty = H - 96; bx0, bx1 = 40, W - 40
            dr.text((bx0, ty - 24), '门控开启时间条（亮=动作模板，暗=静息模板）  开启占比 %.0f%%（演示阈值 0.08）' % (seg['gate'] * 100),
                    fill=MV.SUB, font=MV.font(15))
            dr.line([(bx0, ty + 6), (bx1, ty + 6)], fill=(60, 60, 64), width=2)
            a = seg['alpha'] > 0.5; kk = 0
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
            dr.text((28, H - 30), '混合数据 v9（new_tata+tata 196 文件 70/15/15，train+val 166 训练）· 演示门控 thr=0.08；最终配置 PCK %.4f / 活跃角 %.2f°' % (
                m_fin['pck'], m_fin['ang']), fill=MV.SUB, font=MV.font(14))
            write_img(img); last = img
        for _ in range(5):
            write_img(last)

    # 结束卡: 逐文件表 (30 文件, 两列)
    pck_demo_all = float(np.nanmean(np.concatenate([x['pck'] for x in segs])))
    n_demo_ok = sum(1 for x in segs if x['ok'])
    for _ in range(int(4.0 * FPS)):
        img = Image.new('RGB', (W, H), MV.BG)
        d = ImageDraw.Draw(img)
        d.text((W // 2, 34), '混合数据 v9 · 30 文件测试集小结', fill=MV.FG, font=MV.font(26, True), anchor='mm')
        d.text((W // 2, 68), '最终配置(thr=0.70)：PCK %.4f / MPJPE %.4f / 活跃角 %.2f° / 全部角 %.2f° / E1 %.3f / E3 %.3f；文件级判定 %d/%d' % (
            m_fin['pck'], m_fin['mpjpe'], m_fin['ang'], m_fin['ang_all'], m_fin['e1'], m_fin['e3'], ok, len(f_list)),
            fill=MV.YELLOW, font=MV.font(15), anchor='mm')
        d.text((W // 2, 92), '演示门控口径：全测试集平均 PCK %.4f，文件级判定 %d/%d' % (pck_demo_all, n_demo_ok, len(segs)),
               fill=MV.SUB, font=MV.font(14), anchor='mm')
        cols = [segs[:15], segs[15:]]
        for ci, colseg in enumerate(cols):
            x0 = 30 + ci * 640; y = 116
            d.text((x0, y), '文件', fill=MV.SUB, font=MV.font(13, True))
            d.text((x0 + 190, y), '真值', fill=MV.FG, font=MV.font(13, True))
            d.text((x0 + 340, y), '判定', fill=MV.FG, font=MV.font(13, True))
            d.text((x0 + 470, y), 'PCK', fill=MV.FG, font=MV.font(13, True))
            d.text((x0 + 540, y), '门控', fill=MV.FG, font=MV.font(13, True))
            y += 24
            for seg in colseg:
                col = MV.GREEN if seg['ok'] else MV.YELLOW
                d.text((x0, y), seg['fh'].replace('.npz', '')[:24], fill=MV.FG, font=MV.font(13))
                d.text((x0 + 190, y), seg['true_cn'], fill=MV.SUB, font=MV.font(13))
                d.text((x0 + 340, y), seg['pred_cn'] + ('' if seg['ok'] else ' x'), fill=col,
                       font=MV.font(13, not seg['ok']))
                d.text((x0 + 470, y), '%.2f' % seg['avg'], fill=MV.FG, font=MV.font(13))
                d.text((x0 + 540, y), '%.0f%%' % (seg['gate'] * 100), fill=MV.SUB, font=MV.font(13))
                y += 26
        write_img(img)
    vw.release()
    print('\nsaved ->', out_path, '%.1f MB' % (osp.getsize(out_path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
