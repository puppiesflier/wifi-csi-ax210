"""Setting 1 优化 v5 (方案第3步): 时序卷积 + 窗口统计双分支分类器 (替代 v4 的 576 维 MLP).

动机 (v4 误差分解):
    - 576 维 mean/std/|diff| 丢失了步频/方向/时序信息 -> 文件级动作共识准确率仅 ~0.52
      (walk -> front_walk, left_lift -> right_lift, squat/stand 乱跳);
    - 活跃门控在部分文件欠触发 (跨文件域偏移).
v5 模型 (每受试者单独训练, 3 seed 集成):
    分支1: 全卷积时序网络 Conv1d (输入 192xT, 膨胀卷积感受野 ~3s, 逐帧输出)
    分支2: 窗口统计 MLP (与 v4 相同的 576 维 mean/std/|diff|, 逐帧滚动窗)
    融合后两个头: 活跃 (BCE, 全部帧) + 动作 (CE, 仅动作核心帧, 用 v4 core_mask 标签)
    训练: 随机 96 帧片段稠密监督; 通道增益抖动增强跨文件鲁棒性.
    推理: 逐帧输出采样到 e=st+19 (与 v4 窗口完全对齐) -> 复用 v4b 解码/扫描.

用法:
    python exp_setting1_v5.py --stage train_val     # train75 -> val 概率
    python exp_setting1_v5.py --stage train_test    # train+val91 -> test 概率
    python exp_setting1_v5.py --stage decode        # val 选配置 -> test
"""
import argparse
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v4b as V4B           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
PROB_VAL = osp.join(RES, 'setting1_v5_val_probs.npz')
PROB_TE = osp.join(RES, 'setting1_v5_test_probs.npz')
CROP = 96
N_CROPS = 384
BATCH = 24
EPOCHS = 28


# ------------------------------------------------------------------ stats
def window_stats(amp):
    """(T,192) -> (T,576): 每帧结尾 20 帧窗口的 mean/std/absdiff (与 v4 特征一致)."""
    Tn, C = amp.shape
    cs = np.concatenate([np.zeros((1, C), np.float32), np.cumsum(amp, 0)], 0)
    cs2 = np.concatenate([np.zeros((1, C), np.float32), np.cumsum(amp * amp, 0)], 0)
    d = np.abs(np.diff(amp, axis=0))
    csd = np.concatenate([np.zeros((1, C), np.float32), np.cumsum(d, 0)], 0)
    mean = np.zeros((Tn, C), np.float32)
    std = np.zeros((Tn, C), np.float32)
    ad = np.zeros((Tn, C), np.float32)
    for t in range(Tn):
        lo = max(0, t - 19); hi = t + 1; cnt = hi - lo
        m = (cs[hi] - cs[lo]) / cnt
        mean[t] = m
        v = (cs2[hi] - cs2[lo]) / cnt - m * m
        std[t] = np.sqrt(np.maximum(v, 0))
        if t >= 1:
            lo2 = max(0, t - 19); hi2 = t; cnt2 = hi2 - lo2
            ad[t] = (csd[hi2] - csd[lo2]) / max(cnt2, 1)
    return np.concatenate([mean, std, ad], 1).astype('float32')


# ------------------------------------------------------------------ model
class HybridNet(nn.Module):
    def __init__(self, ci=192, h=64, ns=576, hs=96, nc=11):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(ci, h, 5, padding=2), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(h, h, 3, padding=2, dilation=2), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(h, h, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv1d(h, h, 3, padding=8, dilation=8), nn.ReLU())
        self.stat = nn.Sequential(nn.Linear(ns, hs), nn.ReLU(), nn.Dropout(0.3))
        self.heada = nn.Linear(h + hs, 1)
        self.headc = nn.Linear(h + hs, nc)

    def forward(self, x, xs):
        z = self.convs(x).transpose(1, 2)      # (B,L,h)
        u = self.stat(xs)                      # (B,L,hs)
        f = torch.cat([z, u], -1)
        return self.heada(f).squeeze(-1), self.headc(f)


# ------------------------------------------------------------------ data
def prep_subject(train_recs, subj, REF):
    rs = [r for r in train_recs if r['subject'] == subj]
    amps = [np.abs(r['csi']).astype('float32') for r in rs]
    allamp = np.concatenate(amps, 0)
    mu_a = allamp.mean(0); sd_a = np.maximum(allamp.std(0), 1e-3)
    sts = [window_stats(a) for a in amps]
    allst = np.concatenate([s_[19:] for s_ in sts], 0)
    mu_s = allst.mean(0); sd_s = np.maximum(allst.std(0), 1e-6)
    acts11 = sorted(set(r['action'] for r in rs if r['action'] != 'stand'))
    a2i = {a: i for i, a in enumerate(acts11)}
    items = []
    for r, a, st in zip(rs, amps, sts):
        cm = V4.core_mask(r['kps'], REF[subj], r['action'])
        items.append(dict(amp=a.astype('float32'), stat=st, core=cm,
                          aidx=a2i.get(r['action'], -1) if r['action'] != 'stand' else -1,
                          T=len(a), rec=r))
    return dict(mu_a=mu_a.astype('float32'), sd_a=sd_a.astype('float32'),
                mu_s=mu_s.astype('float32'), sd_s=sd_s.astype('float32'),
                acts11=acts11, items=items)


def train_one_seed(data, seed, epochs=EPOCHS, n_crops=N_CROPS, batch=BATCH, crop=CROP):
    torch.manual_seed(seed); np.random.seed(seed)
    items = data['items']
    net = HybridNet(ci=192, h=64, ns=576, hs=96, nc=len(data['acts11']))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_epoch = max(1, n_crops // batch)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=1e-5)
    mu_a, sd_a = data['mu_a'], data['sd_a']
    mu_s, sd_s = data['mu_s'], data['sd_s']
    n_it = len(items)
    for ep in range(epochs):
        net.train()
        for _ in range(steps_per_epoch):
            X, XS, YA, YC, MC = [], [], [], [], []
            for _b in range(batch):
                it = items[np.random.randint(n_it)]
                Tn = it['T']
                s0 = np.random.randint(0, max(1, Tn - crop + 1))
                seg = it['amp'][s0:s0 + crop]
                st = it['stat'][s0:s0 + crop]
                cm = it['core'][s0:s0 + crop]
                if len(seg) < crop:  # 尾部短文件补零
                    pad = crop - len(seg)
                    seg = np.concatenate([seg, np.zeros((pad, 192), 'float32')], 0)
                    st = np.concatenate([st, np.zeros((pad, 576), 'float32')], 0)
                    cm = np.concatenate([cm, np.zeros(pad, bool)], 0)
                # 通道增益抖动 (模拟跨文件/采集会话差异)
                if np.random.rand() < 0.5:
                    seg = seg * np.exp(np.random.randn(192).astype('float32') * 0.04)
                xn = (seg - mu_a) / sd_a
                sn = (st - mu_s) / sd_s
                X.append(xn.T)                     # (192,crop)
                XS.append(sn)                      # (crop,576)
                YA.append(cm.astype('float32'))
                yc = np.full(crop, -1, dtype=np.int64)
                if it['aidx'] >= 0 and cm.any():
                    yc[cm] = it['aidx']
                YC.append(yc)
            xt = torch.from_numpy(np.stack(X))
            xst = torch.from_numpy(np.stack(XS))
            yat = torch.from_numpy(np.stack(YA))
            yct = torch.from_numpy(np.stack(YC))
            la, lc = net(xt, xst)
            loss_a = F.binary_cross_entropy_with_logits(la, yat)
            m = (yct >= 0)
            loss_c = F.cross_entropy(lc[m], yct[m]) if m.any() else torch.tensor(0.0)
            loss = loss_a + 0.5 * loss_c
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


@torch.no_grad()
def infer_rec(net, data, amp, st):
    mu_a, sd_a = data['mu_a'], data['sd_a']
    mu_s, sd_s = data['mu_s'], data['sd_s']
    xn = (amp - mu_a) / sd_a
    sn = (st - mu_s) / sd_s
    xt = torch.from_numpy(xn.T[None])
    xst = torch.from_numpy(sn[None])
    la, lc = net(xt, xst)
    pa = torch.sigmoid(la)[0].numpy()
    p11 = torch.softmax(lc[0], -1).numpy()
    return pa.astype('float32'), p11.astype('float32')


def train_and_dump(train_recs, eval_recs, REF, out_prob, seeds=(0, 1, 2)):
    torch.set_num_threads(8)
    out = dict(f=[], e=[], y=[], s=[], actv=[], core=[])
    for subj in (1, 2, 3):
        t0 = time.time()
        data = prep_subject(train_recs, subj, REF)
        nets = [train_one_seed(data, sd) for sd in seeds]
        print('  trained subj%d (%d seeds, acts=%d) %.1fs' % (
            subj, len(seeds), len(data['acts11']), time.time() - t0), flush=True)
        ev = [r for r in eval_recs if r['subject'] == subj]
        pa_all, p11_all, f_l, e_l, y_l, actv_l, core_l = [], [], [], [], [], [], []
        for r in ev:
            amp = np.abs(r['csi']).astype('float32')
            st = window_stats(amp)
            pa = np.mean([infer_rec(n, data, amp, st)[0] for n in nets], 0)
            p11 = np.mean([infer_rec(n, data, amp, st)[1] for n in nets], 0)
            cm = V4.core_mask(r['kps'], REF[subj], r['action'])
            Tn = len(amp)
            for e in range(19, Tn):
                pa_all.append(pa[e]); p11_all.append(p11[e])
                f_l.append(r['file']); e_l.append(e); y_l.append(r['action'])
                actv_l.append(bool(cm[e])); core_l.append(bool(cm[e]))
        out['f'] += f_l; out['e'] += e_l; out['y'] += y_l
        out['s'] += [subj] * len(f_l)
        out['actv'] += actv_l; out['core'] += core_l
        out['pa_%d' % subj] = np.array(pa_all, dtype='float32')
        out['p11_%d' % subj] = np.array(p11_all, dtype='float32')
        out['acts11_%d' % subj] = np.array(data['acts11'])
    out['f'] = np.array(out['f']); out['e'] = np.array(out['e'])
    out['y'] = np.array(out['y']); out['s'] = np.array(out['s'])
    out['actv'] = np.array(out['actv']).astype('int8')
    out['core'] = np.array(out['core']).astype('int8')
    np.savez_compressed(out_prob, **out)
    print('saved', out_prob, 'n windows', len(out['f']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train_val', 'train_test', 'decode'])
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}

    if args.stage == 'train_val':
        train_and_dump(train, val, REF, PROB_VAL, seeds=tuple(range(args.seeds)))
        return
    if args.stage == 'train_test':
        train_and_dump(train + val, test, REF, PROB_TE, seeds=tuple(range(args.seeds)))
        return

    if args.stage == 'decode':
        tpl_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_tr.npz'))
        rest_val = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_tr.npz'))
        tpl_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_tpl_trva.npz'))
        rest_te = V3.load_npz_dict(osp.join(RES, 'setting1_v4_rest_trva.npz'))
        D_val = V3.load_probs(PROB_VAL)
        D_te = V3.load_probs(PROB_TE)
        lines = []

        def log(x=''):
            print(x); lines.append(x)

        PC_val = {k: V4B.precompute(D_val, tpl_val, rest_val, k) for k in (1, 5, 9, 15, 21)}
        PC_te = {k: V4B.precompute(D_te, tpl_te, rest_te, k) for k in (1, 5, 9, 15, 21)}
        configs = []
        for agg in ('prob_mean', 'log_mean', 'pa_weight'):
            for k in (1, 5, 9, 15, 21):
                for thr in (0.3, 0.5, 0.6, 0.7):
                    for tau in (0.0, 0.05, 0.1, 0.2, 0.3):
                        for rest_m in ('lie_only', 'action'):
                            configs.append(('hard_%s_k%d_t%.1f_tau%.2f_%s' % (
                                agg, k, thr, tau, rest_m),
                                dict(agg=agg, k=k, thr=thr, tau=tau, rest=rest_m, soft=False)))
        for agg in ('prob_mean', 'pa_weight'):
            for k in (5, 9, 15):
                for tau in (0.0, 0.1, 0.2):
                    for (lo, hi) in ((0.1, 0.5), (0.2, 0.6), (0.3, 0.7)):
                        configs.append(('soft_%s_k%d_tau%.2f_%.1f_%.1f' % (
                            agg, k, tau, lo, hi),
                            dict(agg=agg, k=k, thr=0.0, lo=lo, hi=hi, tau=tau,
                                 rest='lie_only', soft=True)))
        log('=== v5 val 配置扫描 (%d 配置) ===' % len(configs))
        val_res = {}
        for nm, cfg in configs:
            r, *_ = V4B.decode_b(D_val, PC_val[cfg['k']], tpl_val, rest_val, rmap, REF, cfg)
            val_res[nm] = (r, cfg)
        order = sorted(val_res, key=lambda x: -val_res[x][0]['pck'])
        for nm in order[:25]:
            r = val_res[nm][0]
            log('  %-42s PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f facc %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['e1'], r['e3'], r['facc']))
        best_nm = order[0]
        best_r, best_cfg = val_res[best_nm]
        log('val 最优: %s (PCK %.4f MPE %.4f angA %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f)' % (
            best_nm, best_r['pck'], best_r['mpjpe'], best_r['ang'], best_r['e1'],
            best_r['e3'], best_r['facc'], best_r['aacc']))
        log('')
        log('=== v5 test 评估 (同一 val 最优配置) ===')
        (r_te, P_te, sel5_te, Ys_te, Ms_te, f_te, e_te, s_te, y_te, fn_te, act_te) = \
            V4B.decode_b(D_te, PC_te[best_cfg['k']], tpl_te, rest_te, rmap, REF, best_cfg)
        log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
            r_te['pck'], r_te['mpjpe'], r_te['ang'], r_te['ang_all'], r_te['e1'], r_te['e3'],
            r_te['facc'], r_te['aacc']))
        log('  对照 v4 MLP 无回退: PCK 0.8714 | v4b 回退: PCK 0.8941')
        for subj in (1, 2, 3):
            m = s_te[sel5_te] == subj
            rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                                 s_te[sel5_te][m], REF)
            log('  subj%d: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                subj, rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
        log('  逐动作:')
        for a in sorted(set(y_te[sel5_te].tolist())):
            m = y_te[sel5_te] == a
            rr = M.eval_combined(P_te[sel5_te][m], Ys_te[sel5_te][m], Ms_te[sel5_te][m],
                                 s_te[sel5_te][m], REF)
            log('    %-22s n=%3d PCK %.3f angA %.1f facc %.2f aacc %.2f' % (
                a, rr['n'], rr['pck'], rr['ang'],
                float((fn_te[sel5_te][m] == y_te[sel5_te][m]).mean()),
                float((act_te[sel5_te][m] == D_te['actv'].astype(int)[sel5_te][m]).mean())))
        # 保存 val 预测也一并给出 (给融合用)
        (r_tv, P_val, sel5_v, Ys_v, Ms_v, f_v, e_v, s_v, y_v, fn_v, act_v) = \
            V4B.decode_b(D_val, PC_val[best_cfg['k']], tpl_val, rest_val, rmap, REF, best_cfg)
        np.savez_compressed(osp.join(RES, 'setting1_v5_preds.npz'),
                            P_val=P_val[sel5_v], Y_val=Ys_v[sel5_v], M_val=Ms_v[sel5_v],
                            S_val=s_v[sel5_v], f_val=f_v[sel5_v], e_val=e_v[sel5_v],
                            P=P_te[sel5_te], Y=Ys_te[sel5_te], M=Ms_te[sel5_te],
                            S=s_te[sel5_te], f=f_te[sel5_te], e=e_te[sel5_te],
                            y=y_te[sel5_te], file_pred=fn_te[sel5_te],
                            active=act_te[sel5_te].astype(int), cfg=best_nm)
        with open(osp.join(RES, 'setting1_v5_decode.log'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
