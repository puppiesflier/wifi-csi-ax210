"""Setting 1: 同人门控模板 + 回归 A 组 融合（在 val 上选 λ，在 test 上评估）。

模板输出提供「动作类别 -> 姿态模板」的稳定性；A 组回归提供连续细节与 E1 幅度。
融合: P = (1-λ) * P_tpl + λ * P_A   (λ 在 val 上按 PCK 最高选)
用法: python exp_setting1_blend.py [--mode max|mean]
"""
import argparse
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T   # noqa: E402
import make_video_ax210 as V          # noqa: E402
import exp_setting1_template as M     # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
A_DIR = r'D:\WiFi-CSI\results\wiflow_ax210_new_file_boneonly'


def a_predict(records, prep, model, dual=True, stride=5):
    ds = T.SeqDataset(records, prep, stride=stride, dual=dual)
    ds.attach(prep)
    preds = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=128, shuffle=False):
            xa, xd = batch[0], batch[1]
            preds.append(model(xa, xd).numpy())
    pred = np.concatenate(preds)
    src, frame, subj = [], [], []
    for (ri, st, e) in ds.samples:
        r = ds.records[ri]
        src.append(r['file']); frame.append(e); subj.append(r['subject'])
    return pred.astype('float32'), np.array(src), np.array(frame), np.array(subj)


def align(tpl_f, tpl_e, a_src, a_frame):
    amap = {(str(s), int(fr)): i for i, (s, fr) in enumerate(zip(a_src, a_frame))}
    idx = np.array([amap.get((str(f), int(e)), -1) for f, e in zip(tpl_f, tpl_e)])
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='max', choices=['max', 'mean'])
    args = ap.parse_args()
    torch.set_num_threads(8)
    recs = T.load_records(NEW)
    M.REF = T.standing_ref_poses(recs)
    REF = M.REF
    train, val, test = T.split_file_level(recs, seed=42)
    model, prep, info, ck = V.load_model(A_DIR)
    print('A 模型加载: best_ep', ck.get('best_epoch'))

    # ---- A 组在 val 上的预测 ----
    pa_val, src_v, fr_v, sub_v = a_predict(val, prep, model, dual=info['dual'], stride=5)
    np.savez_compressed(r'D:\WiFi-CSI\results\preds_val_A_group.npz',
                        pred=pa_val, src=src_v, frame=fr_v, subject=sub_v)

    dval = np.load(r'D:\WiFi-CSI\results\setting1_template_val_%s.npz' % args.mode, allow_pickle=True)
    Pv, Yv, Mv, Sv = dval['P'], dval['Y'], dval['M'], dval['S']
    fv, ev = dval['f'], dval['e']
    idx = align(fv, ev, src_v, fr_v)
    print('val template n=%d, A matched=%d' % (len(Pv), int((idx >= 0).sum())))
    PA_v = pa_val[idx]
    rT = M.eval_combined(Pv, Yv, Mv, Sv, REF)
    rA = M.eval_combined(PA_v, Yv, Mv, Sv, REF)
    print('val template: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f' % (
        rT['pck'], rT['mpjpe'], rT['ang'], rT['ang_all'], rT['e1']))
    print('val A reg   : PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f' % (
        rA['pck'], rA['mpjpe'], rA['ang'], rA['ang_all'], rA['e1']))
    lambdas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    best = (-1, 0.0, None)
    for lam in lambdas:
        Pb = (1 - lam) * Pv + lam * PA_v
        r = M.eval_combined(Pb, Yv, Mv, Sv, REF)
        print('  val λ=%.2f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f' % (
            lam, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1']))
        if r['pck'] > best[0]:
            best = (r['pck'], lam, r)
    lam = best[1]
    print('val 选中 λ = %.2f' % lam)

    # ---- test ----
    a = np.load(r'D:\WiFi-CSI\results\wiflow_ax210_new_file_boneonly\preds_test.npz', allow_pickle=True)
    dte = np.load(r'D:\WiFi-CSI\results\setting1_template_preds_%s.npz' % args.mode, allow_pickle=True)
    Pt, Yt, Mt, St = dte['P'], dte['Y'], dte['M'], dte['S']
    ft, et = dte['f'], dte['e']
    amap = {(str(a['src'][i]), int(a['frame'][i])): i for i in range(len(a['src']))}
    idxt = np.array([amap.get((str(f), int(e)), -1) for f, e in zip(ft, et)])
    print('test template n=%d, A matched=%d' % (len(Pt), int((idxt >= 0).sum())))
    PA_t = a['pred'][idxt].astype('float32')

    for name, P in [('template', Pt), ('A reg', PA_t), ('blend λ=%.2f' % lam, (1 - lam) * Pt + lam * PA_t)]:
        r = M.eval_combined(P, Yt, Mt, St, REF)
        print('test %-14s: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            name, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))

    Pb = (1 - lam) * Pt + lam * PA_t
    for subj in (1, 2, 3):
        m = (St == subj)
        r = M.eval_combined(Pb[m], Yt[m], Mt[m], St[m], REF)
        print('  subj%d blend: n=%d PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f' % (
            subj, r['n'], r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1']))
    np.savez_compressed(r'D:\WiFi-CSI\results\setting1_blend_preds.npz',
                        P=Pb.astype('float32'), Y=Yt, M=Mt, S=St, f=ft, e=et,
                        lam=lam, mode=args.mode)
    print('saved -> setting1_blend_preds.npz')


if __name__ == '__main__':
    main()
