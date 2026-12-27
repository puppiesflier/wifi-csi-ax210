"""评估 A 组 P1 重训模型 (角度损失 + 时序一致性) 与 A 组基线对比 (含 P0 后处理).

用法: python exp_setting1_A_v2_eval.py [out_dir]  (默认 results/wiflow_ax210_new_file_P1)
"""
import json
import os.path as osp
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_A_postproc as AP     # noqa: E402
import make_setting1_v4_v7_videos as MV  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
OUT = sys.argv[1] if len(sys.argv) > 1 else osp.join(RES, 'wiflow_ax210_new_file_P1')
K = 7


def build(prep):
    return T.DualBranchPoseModel(
        dropout=0.3, residual=True, mean_pose=prep['mean_pose'],
        in_dim=prep['csi_mean'].shape[0],
        diff_dim=prep['prep_diff']['csi_mean'].shape[0],
        with_motion_head=True, arch='native', with_delta_head=False)


def predict_split(model, recs, prep):
    ds = T.SeqDataset(recs, prep, dual=True)
    ds.attach(prep)
    P, Y, M_ = T.predict(model, ds, dual=True)
    files = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples], dtype=object)
    frames = np.array([en for _, _, en in ds.samples], dtype=int)
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples], dtype=int)
    acts = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples], dtype=object)
    return dict(P=P, Y=Y, M=M_, S=subj, files=files, frames=frames, acts=acts)


def fmt(r):
    return 'PCK %.4f MPE %.4f angA %5.2f angAll %5.2f E1 %.3f E3 %.3f' % (
        r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'])


def post(d):
    Ps = AP.smooth_files(d['P'], d['files'], d['frames'], K)
    Q, _ = AP.symmetry_fill(Ps, d['M'])
    return Q.astype('float32')


def lie_mid(d, P):
    """lie 文件中间 1/3 窗口 PCK 与偏离幅度."""
    out = []
    for fh in sorted(set(d['files'][d['acts'] == 'lie'].tolist())):
        m = d['files'] == fh
        n = int(m.sum())
        a, b = n // 3, 2 * n // 3
        ii = np.flatnonzero(m)[a:b]
        dist = np.linalg.norm(P[ii] - d['Y'][ii], axis=-1)
        scale = np.linalg.norm(d['Y'][ii][:, 2] - d['Y'][ii][:, 12], axis=-1)
        hit = (dist <= 0.2 * scale[:, None]) & d['M'][ii] & (scale > .05)[:, None]
        pck = float(hit.sum() / max((d['M'][ii] & (scale > .05)[:, None]).sum(), 1))
        out.append((fh, pck, float(np.linalg.norm(P[ii] - d['Y'][ii], axis=-1).mean())))
    return out


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    train_recs, val_recs, test_recs = T.split_file_level(recs, seed=42)

    ck = torch.load(osp.join(OUT, 'best_pose_model.pth'), map_location='cpu',
                    weights_only=False)
    prep = ck['preprocessing']
    model = build(prep)
    model.load_state_dict(ck['state_dict']); model.eval()
    print('模型: %s  best_epoch=%s val_pck20=%s' % (
        OUT, ck.get('best_epoch'), ck.get('val_pck20')), flush=True)

    res = {}
    data = {}
    for split, rr, apath in (('val', val_recs, osp.join(RES, 'preds_val_A_group.npz')),
                             ('test', test_recs,
                              osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz'))):
        d1 = predict_split(model, rr, prep)
        z = np.load(apath, allow_pickle=True)
        files = np.array([str(x) for x in z['src']], dtype=object)
        frames = z['frame'].astype(int)
        S = z['subject'].astype(int)
        if 'Y' in z:
            Y, M_ = z['Y'].astype('float32'), z['mask'].astype(bool)
            acts = np.array([str(x) for x in z['action']], dtype=object)
        else:
            Y = np.stack([rmap[f]['kps'][int(e)] for f, e in zip(files, frames)]).astype('float32')
            M_ = np.stack([rmap[f]['label_mask'][int(e)] for f, e in zip(files, frames)])
            acts = np.array([rmap[f]['action'] for f in files], dtype=object)
        d0 = dict(P=z['pred'].astype('float32'), Y=Y, M=M_, S=S,
                  files=files, frames=frames, acts=acts)
        # 对齐校验
        assert len(d1['P']) == len(d0['P']), (len(d1['P']), len(d0['P']))
        assert (d1['files'] == d0['files']).all() and (d1['frames'] == d0['frames']).all()
        data[split] = (d0, d1)
        print('\n===== %s =====' % split, flush=True)
        rows = {}
        for nm, dd in (('A组基线', d0), ('P1重训', d1)):
            raw = M.eval_combined(dd['P'], dd['Y'], dd['M'], dd['S'], REF)
            Q = post(dd)
            pp = M.eval_combined(Q, dd['Y'], dd['M'], dd['S'], REF)
            rows[nm] = dict(raw=raw, post=pp)
            print('  %-8s 原始   %s' % (nm, fmt(raw)), flush=True)
            print('  %-8s 后处理 %s' % (nm, fmt(pp)), flush=True)
            lm = lie_mid(dd, Q)
            print('  %-8s lie 中段: %s' % (nm, ', '.join(
                '%s PCK %.3f MPE %.3f' % (f, a, b) for f, a, b in lm)), flush=True)
        res[split] = rows
        if split == 'test':
            # 逐动作
            print('\n  test 逐动作 (后处理口径):', flush=True)
            for a in sorted(set(d0['acts'].tolist())):
                ma = d0['acts'] == a
                r0 = M.eval_combined(post(d0)[ma], d0['Y'][ma], d0['M'][ma], d0['S'][ma], REF)
                r1 = M.eval_combined(post(d1)[ma], d1['Y'][ma], d1['M'][ma], d1['S'][ma], REF)
                print('    %-22s PCK %.4f -> %.4f  angA %5.1f -> %5.1f  angAll %5.1f -> %5.1f' % (
                    a, r0['pck'], r1['pck'], r0['ang'], r1['ang'],
                    r0['ang_all'], r1['ang_all']), flush=True)
        # 保存 P1 预测 (供后续消融/融合)
        np.savez_compressed(
            osp.join(RES, 'preds_%s_P1.npz' % split),
            pred=d1['P'], Y=d1['Y'], mask=d1['M'], src=d1['files'],
            frame=d1['frames'], subject=d1['S'], action=d1['acts'])

    # ---- 对比图: test 2lie1 差帧 (真值 / A组基线后处理 / P1原始 / P1后处理) ----
    try:
        d0, d1 = data['test']
        sel_frames = [199, 239, 264]
        fh = '2lie1.npz'
        imap = {(str(f), int(e)): i for i, (f, e) in enumerate(zip(d0['files'], d0['frames']))}
        picks = [imap[(fh, e)] for e in sel_frames if (fh, e) in imap]
        if picks:
            Q0 = post(d0); Q1 = post(d1)
            W, H = 1200, 760
            img = Image.new('RGB', (W, H), MV.BG)
            dr = ImageDraw.Draw(img)
            dr.text((W // 2, 26), 'A组 P1 重训 (角度+时序) 躺姿帧对比: 真值 / A组基线 / P1原始 / P1+后处理',
                    fill=MV.FG, font=MV.font(20, True), anchor='mm')
            panel = 200; xs = [30, 320, 610, 900]; pad = 8
            allp = np.concatenate([d0['Y'][picks].reshape(-1, 2), Q0[picks].reshape(-1, 2),
                                   Q1[picks].reshape(-1, 2), d1['P'][picks].reshape(-1, 2)], 0)
            xmin, xmax = float(np.quantile(allp[:, 0], .01)), float(np.quantile(allp[:, 0], .99))
            ymin, ymax = float(np.quantile(allp[:, 1], .01)), float(np.quantile(allp[:, 1], .99))
            cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
            scale = min((panel - 2 * pad) / max(xmax - xmin, 1e-6),
                        (panel - 2 * pad) / max(ymax - ymin, 1e-6))
            for r_i, pi in enumerate(picks):
                y0 = 60 + r_i * 225
                for j, (lab, col, pose) in enumerate((
                        ('真值', MV.GREEN, d0['Y'][pi]),
                        ('A组基线+后处理', MV.BLUE, Q0[pi]),
                        ('P1原始', (255, 190, 90), d1['P'][pi]),
                        ('P1+后处理', MV.RED, Q1[pi]))):
                    MV.draw_skel_fixed(dr, pose, col, xs[j], y0, panel, cx, cy, scale, width=3)
                    pc = MV.pck_frame(pose, d0['Y'][pi], d0['M'][pi])
                    dr.text((xs[j] + 4, y0 + 2), '%s f%d PCK %.2f' % (lab, sel_frames[r_i], pc),
                            fill=col, font=MV.font(13, True))
            png = osp.join(RES, 'A组P1_躺姿对比.png')
            img.save(png)
            print('\n对比图: %s' % png, flush=True)
    except Exception as e:
        print('对比图失败: %r' % (e,), flush=True)

    with open(osp.join(RES, 'setting1_A_v2_eval_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
