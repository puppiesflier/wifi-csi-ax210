"""步骤1(域偏移诊断) + 步骤2(新 session 自适应) 在新录制数据上.

- 域偏移: 新 session 逐通道特征均值相对训练统计的偏移 (以训练 std 计), 对比训练文件间偏移.
- 自适应 (只用该录制自己的 CSI, 无标签无真值):
    none         : 原样输入 (训练全局 z-score)
    stand_refit  : 用录制开头站立段 (0~3s) 的特征均值替换为训练站立段均值 -> 再做训练 z-score
    file_center  : 减去本录制全文件特征均值 -> 加回训练全文件均值
    file_zscore  : 用本录制全文件逐通道均值/标准差标准化
    per_file_center_only: 仅减去本录制均值 (不换标准差)
  每种评测: PCK@20 / MPJPE / 活跃角 / 全部角 / E1 / E3 (仅 T-19 帧).
"""
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_A_postproc as AP     # noqa: E402
import exp_setting1_A_v2_eval as E1      # noqa: E402
import exp_test_session_reg as R         # noqa: E402

TEST_DIR = r'D:\WiFi-CSI\cv_csi\test'
NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
A_DIR = osp.join(RES, 'wiflow_ax210_new_file_boneonly')
KS = 31
STAND_SEC = 3.0


def raw_predict(model, prep, csi, mode, fstat):
    """按 mode 改特征后逐帧滑窗预测 (返回 T 帧, 前 19 帧用首帧填充)."""
    feat = T.make_feature(csi, 'ampdiff', 'perlink')
    feat_d = T.make_feature(csi, 'diff', 'perlink')
    mu, sd = prep['csi_mean'], prep['csi_std']
    mu2, sd2 = prep['prep_diff']['csi_mean'], prep['prep_diff']['csi_std']
    if mode == 'none':
        pass
    elif mode == 'file_center':
        feat = feat - fstat['all_mean'] + fstat['train_mean']
        feat_d = feat_d - fstat['all_mean_d'] + fstat['train_mean_d']
    elif mode == 'stand_refit':
        feat = feat - fstat['stand_mean'] + fstat['train_stand_mean']
        feat_d = feat_d - fstat['stand_mean_d'] + fstat['train_stand_mean_d']
    elif mode == 'file_zscore':
        feat = (feat - fstat['all_mean']) / fstat['all_std']
        feat_d = (feat_d - fstat['all_mean_d']) / fstat['all_std_d']
        mu = np.zeros_like(mu); sd = np.ones_like(sd)
        mu2 = np.zeros_like(mu2); sd2 = np.ones_like(sd2)
    else:
        raise ValueError(mode)
    n = len(csi)
    ends = np.arange(T.WINDOW - 1, n)
    xs1 = np.stack([((feat[e - 19:e + 1] - mu) / sd).T for e in ends])
    xs2 = np.stack([((feat_d[e - 19:e + 1] - mu2) / sd2).T for e in ends])
    P = []
    with torch.no_grad():
        for i in range(0, len(ends), 128):
            x1 = torch.from_numpy(xs1[i:i + 128].astype('float32'))
            x2 = torch.from_numpy(xs2[i:i + 128].astype('float32'))
            P.append(model(x1, x2).cpu().numpy())
    P = np.concatenate(P, 0).astype('float32')
    full = np.zeros((n, 15, 2), dtype='float32')
    full[ends] = P
    full[:T.WINDOW - 1] = P[0]
    return full


def main():
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = R.load_new_records()
    tr_recs = T.load_records(NEW)
    REF = T.standing_ref_poses(tr_recs); M.REF = REF
    ck = torch.load(osp.join(A_DIR, 'best_pose_model.pth'), map_location='cpu', weights_only=False)
    prep = ck['preprocessing']
    model = E1.build(prep); model.load_state_dict(ck['state_dict']); model.eval()
    mu, sd = prep['csi_mean'], prep['csi_std']
    mu2, sd2 = prep['prep_diff']['csi_mean'], prep['prep_diff']['csi_std']

    # ---------- 步骤1: 域偏移统计 ----------
    # 训练集特征统计 (全训练文件, 与 prep 一致)
    trF, trFd = [], []
    tr_stand_mean = None; tr_stand_d = None
    for r in tr_recs:
        f = T.make_feature(r['csi'], 'ampdiff', 'perlink')
        fd = T.make_feature(r['csi'], 'diff', 'perlink')
        trF.append(f); trFd.append(fd)
    tr_all = np.concatenate(trF, 0); tr_alld = np.concatenate(trFd, 0)
    print('训练特征均值 vs prep csi_mean maxdiff: %.5f' % float(np.abs(tr_all.mean(0) - mu).max()), flush=True)
    # 训练站立段 (每文件前 3s 且真值为 stand 的帧): 用站姿文件
    stand_parts = [T.make_feature(r['csi'], 'ampdiff', 'perlink')[:int(STAND_SEC * 20)]
                   for r in tr_recs if r['action'] == 'stand']
    stand_parts_d = [T.make_feature(r['csi'], 'diff', 'perlink')[:int(STAND_SEC * 20)]
                     for r in tr_recs if r['action'] == 'stand']
    tr_stand_mean = np.concatenate(stand_parts, 0).mean(0)
    tr_stand_mean_d = np.concatenate(stand_parts_d, 0).mean(0)
    # 训练文件间偏移 (每个文件均值 vs 全局均值) 的 std, 作为"正常波动"参照
    file_means = np.stack([f.mean(0) for f in trF])
    file_sd = file_means.std(0)
    print('\n===== 步骤1: 新 session 逐通道偏移 (|z| = |新均值-训练均值| / 训练std) =====', flush=True)
    all_stats = {}
    for r in recs:
        csi = r['csi']
        f = T.make_feature(csi, 'ampdiff', 'perlink')
        fd = T.make_feature(csi, 'diff', 'perlink')
        nst = int(STAND_SEC * 20)
        carr = {
            'all_mean': f.mean(0), 'all_std': f.std(0),
            'all_mean_d': fd.mean(0), 'all_std_d': fd.std(0),
            'stand_mean': f[:nst].mean(0), 'stand_mean_d': fd[:nst].mean(0),
            'train_mean': mu, 'train_mean_d': mu2,
            'train_stand_mean': tr_stand_mean, 'train_stand_mean_d': tr_stand_mean_d,
        }
        all_stats[r['file']] = carr
        sh = (carr['all_mean'] - mu) / sd
        sh_d = (carr['all_mean_d'] - mu2) / sd2
        fv = file_sd[:192] / sd[:192]
        print('%-7s 全文件: amp |z|均值 %.2f (max %.2f, >1占比 %.0f%%) diff |z|均值 %.2f ; 训练文件间波动 |z|均值 %.2f ; 各链路 amp|z|: %s' % (
            r['file'], np.abs(sh[:192]).mean(), np.abs(sh[:192]).max(),
            100 * (np.abs(sh[:192]) > 1).mean(), np.abs(sh_d[192:]).mean(),
            float(fv[:192].mean()),
            ' '.join('%.2f' % np.abs(sh[i * 48:(i + 1) * 48]).mean() for i in range(4))), flush=True)

    # ---------- 步骤2: 自适应方案评测 ----------
    print('\n===== 步骤2: 新 session 自适应 =====', flush=True)
    modes = ['none', 'stand_refit', 'file_center', 'file_zscore']
    out = {}
    for r in recs:
        carr = all_stats[r['file']]
        n = len(r['csi'])
        mv = np.arange(n) >= T.WINDOW - 1
        ref = REF[r['subject']]
        Y, Mm = r['kps'], r['label_mask']
        rows = {}
        line = '%-7s' % r['file']
        for mode in modes:
            raw = raw_predict(model, prep, r['csi'], mode, carr)
            Ps = AP.smooth_files(raw, np.array([r['file']] * n, dtype=object), np.arange(n), KS)
            Q, _ = AP.symmetry_fill(Ps, Mm)
            m_ = M.eval_combined(Q[mv], Y[mv], Mm[mv], np.full(int(mv.sum()), r['subject']), REF)
            devp = float(np.linalg.norm(Q[mv] - ref, axis=-1)[Mm[mv]].mean())
            devt = float(np.linalg.norm(Y[mv] - ref, axis=-1)[Mm[mv]].mean())
            rows[mode] = dict(m_, dev_pred=devp, dev_true=devt)
            line += ' | %s: PCK %.3f E1 %.2f dev %.3f' % (mode, m_['pck'], m_['e1'], devp)
        out[r['file']] = rows
        print(line, flush=True)
    with open(osp.join(RES, 'test_session_adapt_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('\n已保存 test_session_adapt_results.json', flush=True)


if __name__ == '__main__':
    main()
