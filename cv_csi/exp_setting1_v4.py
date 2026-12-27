"""Setting 1 优化 v4 (方案第1步): 动作核心帧 (core-frame) 定义 -> 干净活跃标签 + 核心帧模板.

诊断结论 (v3):
    - lie 文件是 "站立 -> 躺下 -> 起身 -> 站立" 的完整过程, 真正躺姿只占 15~25%;
    - 但旧的 active_flag (相对站姿 REF 的关节偏离 > THR) 在 lie 文件上几乎全为 1
      (lie 文件里的站姿手臂/腿部与 REF 偏离 0.10~0.15 > 0.044), 于是:
        (a) lie 模板被大量站姿/过渡帧污染 (均值接近站姿);
        (b) 活跃分类器/11 类分类器把整份 lie 文件当动作正样本训练;
    - 其他动作文件的站姿/过渡帧也都带着动作标签进入 11 类训练.

v4 修改 (不改特征, 不改模型结构):
    1) core_mask: 只用姿态本身定义 "动作核心帧":
         lie: 水平跨度 |ankleR.x-nose.x|+|ankleL.x-nose.x| > 0.25 且偏离 > 0.25
         其他动作: max关节偏离 > max(THR, 0.4 * 文件内最大偏离)
         stand: 全 0
    2) 活跃标签 = core_mask; 11 类分类器只用动作核心帧训练 (去掉站姿/过渡帧噪声)
    3) 模板 = 该 (受试者,动作) 训练文件核心帧的均值 (stand = stand 文件均值)
    4) 解码仍用 v3 的文件级共识 / 平滑门控, 配置在 val 上选

用法:
    python exp_setting1_v4.py --stage offline      # 模板替换 + 新标签 oracle (不重训)
    python exp_setting1_v4.py --stage train_val    # train75 -> val 概率 (新标签)
    python exp_setting1_v4.py --stage train_test   # train+val91 -> test 概率 (新标签)
    python exp_setting1_v4.py --stage decode       # val 选配置 -> test
    python exp_setting1_v4.py --stage blend        # 与 A 组回归融合 (val 选 λ)
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v2 as V2             # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
FAC = 0.4
PROB_VAL = osp.join(RES, 'setting1_v4_val_probs.npz')
PROB_TE = osp.join(RES, 'setting1_v4_test_probs.npz')
TPL_VAL = osp.join(RES, 'setting1_v4_tpl_tr.npz')
TPL_TE = osp.join(RES, 'setting1_v4_tpl_trva.npz')
REST_VAL = osp.join(RES, 'setting1_v4_rest_tr.npz')
REST_TE = osp.join(RES, 'setting1_v4_rest_trva.npz')
A_VAL = osp.join(RES, 'preds_val_A_group.npz')
A_TE = osp.join(RES, 'wiflow_ax210_new_file_boneonly', 'preds_test.npz')


# ------------------------------------------------------------------ core mask
def core_mask(kps, ref, action, fac=FAC):
    """动作核心帧 (只用姿态, 不用 CSI): (T,) bool."""
    d = np.linalg.norm(kps - ref, axis=-1).max(1)
    if action == 'stand':
        return np.zeros(len(kps), dtype=bool)
    if action == 'lie':
        hs = np.abs(kps[:, 11, 0] - kps[:, 0, 0]) + np.abs(kps[:, 12, 0] - kps[:, 0, 0])
        return (hs > 0.25) & (d > 0.25)
    return d > max(M.THR, fac * float(d.max()))


def core_templates_from(recs, REF, fac=FAC):
    out = {}
    for subj in (1, 2, 3):
        ref_sub = REF[subj]
        for a in sorted(set(r['action'] for r in recs if r['subject'] == subj)):
            ks = []
            for r in recs:
                if r['subject'] != subj or r['action'] != a:
                    continue
                if a == 'stand':
                    ks.append(r['kps'].mean(0))
                    continue
                cm = core_mask(r['kps'], ref_sub, a, fac)
                if cm.sum() >= 5:
                    ks.append(r['kps'][cm].mean(0))
            if not ks:  # 极端兜底: 该动作无核心帧 -> 全文件均值
                ks = [r['kps'].mean(0) for r in recs
                      if r['subject'] == subj and r['action'] == a] or [ref_sub]
            out[(subj, a)] = np.stack(ks).mean(0)
    return out


def rest_templates_from(recs, REF, fac=FAC):
    """非核心帧 ("该动作采集时的静止姿态") 模板: lie 文件里就是镜像站姿."""
    out = {}
    for subj in (1, 2, 3):
        ref_sub = REF[subj]
        for a in sorted(set(r['action'] for r in recs if r['subject'] == subj)):
            ks = []
            for r in recs:
                if r['subject'] != subj or r['action'] != a:
                    continue
                if a == 'stand':
                    ks.append(r['kps'].mean(0))
                    continue
                cm = core_mask(r['kps'], ref_sub, a, fac)
                nm = ~cm
                if nm.sum() >= 5:
                    ks.append(r['kps'][nm].mean(0))
            out[(subj, a)] = np.stack(ks).mean(0) if ks else ref_sub
    return out


# ------------------------------------------------------------------ features
def build_feats_v4(recs, REF, stride=1, fac=FAC):
    X, y, f, e_idx, subj, actv, core = [], [], [], [], [], [], []
    for r in recs:
        amp = np.abs(r['csi']).astype('float32')
        n = len(amp)
        cm = core_mask(r['kps'], REF[r['subject']], r['action'], fac)
        for st in range(0, n - 20 + 1, stride):
            seg = amp[st:st + 20]
            X.append(np.concatenate([seg.mean(0), seg.std(0),
                                     np.abs(np.diff(seg, axis=0)).mean(0)]).astype('float32'))
            y.append(r['action']); f.append(r['file']); e_idx.append(st + 19)
            subj.append(r['subject']); actv.append(bool(cm[st + 19]))
            core.append(bool(cm[st + 19]))
    return (np.stack(X), np.array(y), np.array(f), np.array(e_idx),
            np.array(subj), np.array(actv), np.array(core))


def train_per_subject_v4(tr_recs, subj, FEAT, REF, seeds=(0, 1, 2), hidden=(256, 64),
                         dropout=0.3, epochs=40):
    X, y, f, e, s, actv, core = FEAT
    sel = (s == subj)
    Xs, ys, asv, cs = X[sel], y[sel], actv[sel], core[sel]
    acts = sorted(set(ys.tolist()))
    a2i = {a: i for i, a in enumerate(acts)}
    yi = np.array([a2i[a] for a in ys])
    mu = Xs.mean(0); sd = np.maximum(Xs.std(0), 1e-6)
    Xn = (Xs - mu) / sd
    acts11 = [a for a in acts if a != 'stand']
    a2i11 = {a: i for i, a in enumerate(acts11)}
    m11 = np.array([a in a2i11 for a in ys]) & cs          # 只用核心帧训练动作分类
    y11 = np.array([a2i11[a] for a in ys[m11]])
    c12 = [V2.fit_mlp(Xn, yi, len(acts), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    ca = [V2.fit_mlp(Xn, asv.astype(int), 2, seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
          for sd_ in seeds]
    c11 = [V2.fit_mlp(Xn[m11], y11, len(acts11), seed=sd_, epochs=epochs, hidden=hidden, dropout=dropout)
           for sd_ in seeds]
    return dict(kind='per_subject', clf12=c12, clfa=ca, clf11=c11, acts=acts,
                acts11=acts11, a2i=a2i, mu=mu, sd=sd, ref_sub=REF[subj])


def train_and_dump(train_recs, eval_recs, tpl_recs, REF, out_prob, out_tpl, seeds=(0, 1, 2)):
    FEAT_TR = build_feats_v4(train_recs, REF, stride=1)
    models = {}
    for subj in (1, 2, 3):
        models[subj] = train_per_subject_v4(train_recs, subj, FEAT_TR, REF, seeds=seeds,
                                            hidden=(256, 64), dropout=0.3, epochs=40)
        print('  trained subj%d (%d seeds)' % (subj, len(seeds)), flush=True)
    FEAT_EV = build_feats_v4(eval_recs, REF, stride=1)
    X, y, f, e, s, actv, core = FEAT_EV
    out = dict(f=f, e=e, y=y, s=s, actv=actv.astype('int8'), core=core.astype('int8'))
    for subj in (1, 2, 3):
        mk = (s == subj)
        if mk.sum() == 0:
            continue
        p12, pa, p11 = V2.predict_model(models[subj], X[mk], s[mk], None)
        out['pa_%d' % subj] = pa.astype('float32')
        out['p11_%d' % subj] = p11.astype('float32')
        out['p12_%d' % subj] = p12.astype('float32')
        out['acts11_%d' % subj] = np.array(models[subj]['acts11'])
    np.savez_compressed(out_prob, **out)
    V3.save_npz_dict(out_tpl, core_templates_from(tpl_recs, REF))
    V3.save_npz_dict(out_tpl.replace('_tpl_', '_rest_'), rest_templates_from(tpl_recs, REF))
    print('saved', out_prob, 'n windows', len(f))


# ------------------------------------------------------------------ eval utils
def subset_metrics(P, Y, M_, S, f, e, names, active, y, REF, tag=''):
    sel5 = (e % 5 == 4)
    r = M.eval_combined(P[sel5], Y[sel5], M_[sel5], S[sel5], REF)
    r['acc'] = float((names[sel5] == y[sel5]).mean())
    return r, sel5


def split_recs_of(recs, split):
    files = set(r['file'] for r in split)
    return [r for r in recs if r['file'] in files]


def oracle_arrays(split_recs, REF, tpl, mode, rest=None):
    """oracle 模板预测: mode='core' (新标签, 非核心用 stand) /
    'core_rest' (新标签, 非核心用该动作 rest 模板) / 'old' (旧 active_flag)."""
    Ps, Ys, Ms, Ss, ys = [], [], [], [], []
    for r in split_recs:
        ref = REF[r['subject']]
        if mode == 'old':
            act = M.active_flag(r['kps'], ref)
        else:
            act = core_mask(r['kps'], ref, r['action'])
        n = len(r['kps'])
        for e in range(4, n, 5):
            key = r['subject'], (r['action'] if act[e] else 'stand')
            if mode == 'core_rest' and not act[e]:
                key = r['subject'], r['action']
                P = rest.get(key, tpl.get(key, REF[r['subject']]))
            else:
                P = tpl.get(key, REF[r['subject']])
            Ps.append(P)
            Ys.append(r['kps'][e]); Ms.append(r['label_mask'][e])
            Ss.append(r['subject']); ys.append(r['action'])
    return (np.stack(Ps).astype('float32'), np.stack(Ys).astype('float32'),
            np.stack(Ms), np.array(Ss), np.array(ys))


def report_oracle(split_recs, REF, tpl, mode, log, title, rest=None):
    P, Y, M_, S, y = oracle_arrays(split_recs, REF, tpl, mode, rest)
    r = M.eval_combined(P, Y, M_, S, REF)
    log('%s: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
        title, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
    for a in sorted(set(y.tolist())):
        m = (y == a)
        rr = M.eval_combined(P[m], Y[m], M_[m], S[m], REF)
        log('    %-22s n=%3d PCK %.3f angA %.1f' % (a, rr['n'], rr['pck'], rr['ang']))
    return r


def decode_split_v4(d, tpl, rest, rmap, REF, cfg):
    """v4 解码: 活跃帧用核心帧模板; 非活跃帧用 rest 模板 (动作级 rest 或 stand)."""
    f, e, y, s = d['f'], d['e'], d['y'], d['s']
    n = len(f)
    k = cfg['k']; thr = cfg['thr']; mode = cfg.get('mode', 'file_all')
    rest_mode = cfg.get('rest', 'action')
    P = np.zeros((n, 15, 2), dtype='float32')
    names = np.empty(n, dtype=object)
    file_names = np.empty(n, dtype=object)
    active = np.zeros(n, dtype=bool)
    for sj in (1, 2, 3):
        mk = np.flatnonzero(s == sj)
        if len(mk) == 0:
            continue
        fs, es = f[mk], e[mk]
        pa = d['pa_%d' % sj].astype('float64')
        p11 = d['p11_%d' % sj].astype('float64')
        acts11 = [str(a) for a in d['acts11_%d' % sj]]
        pa_s = V3.smooth_all(pa, fs, es, k)
        p11_s = V3.smooth_all(p11, fs, es, k)
        if cfg.get('vit_pen', 0) > 0:
            act_s = np.zeros(len(mk), dtype=bool)
            for fh in np.unique(fs):
                ii = np.flatnonzero(fs == fh)
                ordr = ii[np.argsort(es[ii])]
                act_s[ordr] = V3.viterbi_bin(pa_s[ordr], cfg['vit_pen']).astype(bool)
        else:
            act_s = pa_s > thr
        cls_frame = p11_s.argmax(1)
        cls_file = np.zeros(len(mk), dtype=int)
        for fh in np.unique(fs):
            ii = np.flatnonzero(fs == fh)
            if mode == 'per_frame':
                cls_file[ii] = cls_frame[ii]
                continue
            if mode == 'file_all':
                score = np.log(np.clip(p11_s[ii], 1e-9, 1)).mean(0)
            elif mode == 'file_active':
                sel = ii[act_s[ii]]
                if len(sel) == 0:
                    cls_file[ii] = -1; continue
                score = np.log(np.clip(p11_s[sel], 1e-9, 1)).mean(0)
            elif mode == 'file_pa_weight':
                score = (p11_s[ii] * pa_s[ii, None]).sum(0)
            elif mode == 'file_all_sum':
                score = p11_s[ii].sum(0)
            else:
                raise ValueError(mode)
            cls_file[ii] = int(score.argmax())
        P_sub = np.zeros((len(mk), 15, 2), dtype='float32')
        names_sub = np.empty(len(mk), dtype=object)
        for j in range(len(mk)):
            a_file = acts11[cls_file[j]] if cls_file[j] >= 0 else 'stand'
            file_names[mk[j]] = a_file
            if act_s[j]:
                a = acts11[cls_frame[j]] if mode == 'per_frame' else a_file
                names_sub[j] = a
                P_sub[j] = tpl[(sj, a)]
            else:
                names_sub[j] = 'stand'
                if rest_mode == 'action' and cls_file[j] >= 0:
                    P_sub[j] = rest.get((sj, a_file), rest[(sj, 'stand')])
                else:
                    P_sub[j] = rest[(sj, 'stand')]
        P[mk] = P_sub; names[mk] = names_sub; active[mk] = act_s
    sel5 = (e % 5 == 4)
    Ys = np.stack([rmap[ff]['kps'][int(ee)] for ff, ee in zip(f, e)])
    Ms = np.stack([rmap[ff]['label_mask'][int(ee)] for ff, ee in zip(f, e)])
    r = M.eval_combined(P[sel5], Ys[sel5].astype('float32'), Ms[sel5], s[sel5], REF)
    actv = d['actv'].astype(int)
    r['aacc'] = float((active[sel5] == actv[sel5]).mean())
    r['acc'] = float((names[sel5] == y[sel5]).mean())
    r['facc'] = float((file_names[sel5] == y[sel5]).mean())
    return r, P, names, active, sel5, Ys, Ms, f, e, s, y, file_names


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['offline', 'train_val', 'train_test', 'decode', 'blend'])
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(8)
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}

    if args.stage == 'offline':
        lines = []

        def log(x=''):
            print(x); lines.append(x)

        log('=== v4 离线实验: 核心帧模板替换 + 新标签 oracle (不重训分类器) ===')
        tpl_val_old = V3.load_npz_dict(osp.join(RES, 'setting1_v3_tpl_tr.npz'))
        tpl_te_old = V3.load_npz_dict(osp.join(RES, 'setting1_v3_tpl_trva.npz'))
        tpl_val_new = core_templates_from(train, REF)
        tpl_te_new = core_templates_from(train + val, REF)
        rest_val_new = rest_templates_from(train, REF)
        rest_te_new = rest_templates_from(train + val, REF)
        # 模板差异 (lie / squat)
        for subj in (1, 2, 3):
            for a in ('lie', 'squat', 'sit'):
                if (subj, a) in tpl_val_old and (subj, a) in tpl_val_new:
                    dd = np.linalg.norm(tpl_val_new[(subj, a)] - tpl_val_old[(subj, a)], axis=-1).mean()
                    dn = np.linalg.norm(tpl_val_new[(subj, a)] - REF[subj], axis=-1).mean()
                    do = np.linalg.norm(tpl_val_old[(subj, a)] - REF[subj], axis=-1).mean()
                    log('  模板 subj%d %-6s 新-旧偏离 %.3f | 新距站姿 %.3f 旧距站姿 %.3f' % (
                        subj, a, dd, dn, do))
        # 用 v3 概率 + 新模板 (核心帧模板)
        D_val = V3.load_probs(osp.join(RES, 'setting1_v3_val_probs.npz'))
        cfg = dict(k=21, thr=0.7, mode='file_all', soft='hard')
        log('')
        log('--- 解码 (v3 概率, v3 最优配置 file_all k21 t0.7) ---')
        for nm, tpl in (('v3旧模板', tpl_val_old), ('v4核心帧模板', tpl_val_new)):
            r, *_ = V3.decode_split(D_val, tpl, rmap, REF, cfg)
            log('  val  %-14s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
        log('')
        log('--- val oracle (真值活跃+真值动作 -> 对应模板) ---')
        report_oracle(split_recs_of(recs, val), REF, tpl_val_old, 'old', log, '  val 旧标签+旧模板')
        report_oracle(split_recs_of(recs, val), REF, tpl_val_new, 'core', log, '  val 核心帧标签+核心帧模板')
        report_oracle(split_recs_of(recs, val), REF, tpl_val_new, 'core_rest', log,
                      '  val 核心帧标签+核心模板+动作rest模板', rest=rest_val_new)
        log('')
        # test: v3 概率 (来自 train+val 训练) + 新模板
        D_te = V3.load_probs(osp.join(RES, 'setting1_v3_test_probs.npz'))
        log('--- test (v3 概率, v3 最优配置, 仅替换模板) ---')
        for nm, tpl in (('v3旧模板', tpl_te_old), ('v4核心帧模板', tpl_te_new)):
            r, P, names, active, sel5, Ys, Ms, f, e, s, y = V3.decode_split(
                D_te, tpl, rmap, REF, cfg)
            log('  test %-14s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
            for a in ('lie', 'squat', 'stand'):
                m = (y[sel5] == a)
                if m.any():
                    rr = M.eval_combined(P[sel5][m], Ys[sel5][m], Ms[sel5][m], s[sel5][m], REF)
                    log('      %-6s n=%3d PCK %.3f angA %.1f' % (a, rr['n'], rr['pck'], rr['ang']))
        log('')
        log('--- test oracle (真值活跃+真值动作 -> 对应模板) ---')
        report_oracle(split_recs_of(recs, test), REF, tpl_te_old, 'old', log, '  test 旧标签+旧模板')
        report_oracle(split_recs_of(recs, test), REF, tpl_te_new, 'core', log, '  test 核心帧标签+核心帧模板')
        report_oracle(split_recs_of(recs, test), REF, tpl_te_new, 'core_rest', log,
                      '  test 核心帧标签+核心模板+动作rest模板', rest=rest_te_new)
        with open(osp.join(RES, 'setting1_v4_offline.log'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')
        return

    if args.stage == 'train_val':
        train_and_dump(train, val, train, REF, PROB_VAL, TPL_VAL,
                       seeds=tuple(range(args.seeds)))
        return
    if args.stage == 'train_test':
        train_and_dump(train + val, test, train + val, REF, PROB_TE, TPL_TE,
                       seeds=tuple(range(args.seeds)))
        return

    if args.stage == 'decode':
        tpl_val = V3.load_npz_dict(TPL_VAL)
        tpl_te = V3.load_npz_dict(TPL_TE)
        rest_val = V3.load_npz_dict(REST_VAL)
        rest_te = V3.load_npz_dict(REST_TE)
        lines = []

        def log(x=''):
            print(x); lines.append(x)

        D_val = V3.load_probs(PROB_VAL)
        D_te = V3.load_probs(PROB_TE)
        configs = []
        for rest_mode in ('action', 'stand'):
            for mode in ('file_all', 'file_active', 'file_pa_weight', 'per_frame'):
                for k in (5, 9, 15, 21):
                    for thr in (0.3, 0.5, 0.6, 0.7):
                        configs.append(('%s_%s_k%d_t%.1f' % (mode, rest_mode, k, thr),
                                        dict(k=k, thr=thr, mode=mode, rest=rest_mode)))
        log('=== v4 val 配置扫描 (train75 训练, 核心帧标签/模板/动作rest模板) ===')
        val_res = {}
        for nm, cfg in configs:
            r, *_ = decode_split_v4(D_val, tpl_val, rest_val, rmap, REF, cfg)
            val_res[nm] = r
            log('  %-38s PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
                nm, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'],
                r['facc'], r['aacc']))
        best_nm = max(val_res, key=lambda x: val_res[x]['pck'])
        best_cfg = dict(configs)[best_nm]
        log('val 最优: %s (PCK %.4f)' % (best_nm, val_res[best_nm]['pck']))
        top5 = sorted(val_res, key=lambda x: -val_res[x]['pck'])[:5]
        log('val top5: ' + ', '.join('%s %.4f' % (x, val_res[x]['pck']) for x in top5))

        (r_tv, P_val, names_val, act_val, sel5_v, Ys_v, Ms_v, f_v, e_v, s_v, y_v, fn_v) = \
            decode_split_v4(D_val, tpl_val, rest_val, rmap, REF, best_cfg)
        log('')
        log('=== v4 test 评估 (train+val91 训练, 核心帧标签/模板/动作rest模板) ===')
        (r_te, P_te, names_te, act_te, sel5_te, Ys_te, Ms_te, f_te, e_te, s_te, y_te, fn_te) = \
            decode_split_v4(D_te, tpl_te, rest_te, rmap, REF, best_cfg)
        log('best config %s' % best_nm)
        log('val : PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
            r_tv['pck'], r_tv['mpjpe'], r_tv['ang'], r_tv['ang_all'], r_tv['e1'], r_tv['e3'],
            r_tv['facc'], r_tv['aacc']))
        log('test: PCK %.4f MPJPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f facc %.3f aacc %.3f' % (
            r_te['pck'], r_te['mpjpe'], r_te['ang'], r_te['ang_all'], r_te['e1'], r_te['e3'],
            r_te['facc'], r_te['aacc']))
        log('  对照 v3 模板 (file_all k21 t0.7): PCK 0.8609 MPJPE 0.0238 angA 22.94 angAll 9.24 E1 0.477 E3 0.394')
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
        log('')
        report_oracle(split_recs_of(recs, test), REF, tpl_te, 'core_rest', log,
                      '  test oracle (核心帧标签/模板+动作rest模板)', rest=rest_te)
        np.savez_compressed(osp.join(RES, 'setting1_v4_preds.npz'),
                            P_val=P_val[sel5_v], Y_val=Ys_v[sel5_v], M_val=Ms_v[sel5_v],
                            S_val=s_v[sel5_v], f_val=f_v[sel5_v], e_val=e_v[sel5_v],
                            P=P_te[sel5_te], Y=Ys_te[sel5_te], M=Ms_te[sel5_te],
                            S=s_te[sel5_te], f=f_te[sel5_te], e=e_te[sel5_te],
                            y=y_te[sel5_te], pred=names_te[sel5_te],
                            file_pred=fn_te[sel5_te],
                            active=act_te[sel5_te].astype(int), cfg=best_nm)
        with open(osp.join(RES, 'setting1_v4_decode.log'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')
        return

    if args.stage == 'blend':
        d = np.load(osp.join(RES, 'setting1_v4_preds.npz'), allow_pickle=True)
        av = np.load(A_VAL, allow_pickle=True)
        at = np.load(A_TE, allow_pickle=True)
        amap = {(str(av['src'][i]), int(av['frame'][i])): i for i in range(len(av['src']))}
        idxv = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f_val'], d['e_val'])])
        print('val matched', (idxv >= 0).sum(), '/', len(idxv))
        PA_v = av['pred'][idxv].astype('float32')
        Pv, Yv, Mv, Sv = d['P_val'], d['Y_val'], d['M_val'], d['S_val']
        print('val template: PCK %.4f' % M.eval_combined(Pv, Yv, Mv, Sv, REF)['pck'])
        best = (-1, 0.0)
        for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
            r = M.eval_combined((1 - lam) * Pv + lam * PA_v, Yv, Mv, Sv, REF)
            print('  val λ=%.2f PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                lam, r['pck'], r['mpjpe'], r['ang'], r['e1']))
            if r['pck'] > best[0]:
                best = (r['pck'], lam)
        lam = best[1]
        print('val 选中 λ=%.2f (PCK %.4f)' % (lam, best[0]))
        lam_sub = {}
        for subj in (1, 2, 3):
            m = Sv == subj
            bb = (-1, lam)
            for l2 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]:
                r = M.eval_combined((1 - l2) * Pv[m] + l2 * PA_v[m], Yv[m], Mv[m], Sv[m], REF)
                if r['pck'] > bb[0]:
                    bb = (r['pck'], l2)
            lam_sub[subj] = bb[1]
            print('  val subj%d best λ=%.2f PCK %.4f' % (subj, bb[1], bb[0]))
        amap = {(str(at['src'][i]), int(at['frame'][i])): i for i in range(len(at['src']))}
        idxt = np.array([amap.get((str(ff), int(ee)), -1) for ff, ee in zip(d['f'], d['e'])])
        print('test matched', (idxt >= 0).sum(), '/', len(idxt))
        PA_t = at['pred'][idxt].astype('float32')
        Pt, Yt, Mt, St = d['P'], d['Y'], d['M'], d['S']
        print('test template: ', {k: round(v, 4) for k, v in M.eval_combined(Pt, Yt, Mt, St, REF).items()})
        Pb = (1 - lam) * Pt + lam * PA_t
        r = M.eval_combined(Pb, Yt, Mt, St, REF)
        print('test blend λ=%.2f: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            lam, r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3']))
        Pbs = np.zeros_like(Pt)
        for subj in (1, 2, 3):
            m = St == subj
            Pbs[m] = (1 - lam_sub[subj]) * Pt[m] + lam_sub[subj] * PA_t[m]
            rr = M.eval_combined(Pbs[m], Yt[m], Mt[m], St[m], REF)
            print('  subj%d λ=%.2f: n=%d PCK %.4f MPE %.4f angA %.2f E1 %.3f' % (
                subj, lam_sub[subj], rr['n'], rr['pck'], rr['mpjpe'], rr['ang'], rr['e1']))
        rs = M.eval_combined(Pbs, Yt, Mt, St, REF)
        print('test blend per-subj λ: PCK %.4f MPE %.4f angA %.2f angAll %.2f E1 %.3f E3 %.3f' % (
            rs['pck'], rs['mpjpe'], rs['ang'], rs['ang_all'], rs['e1'], rs['e3']))
        np.savez_compressed(osp.join(RES, 'setting1_v4_blend_preds.npz'),
                            P=Pb.astype('float32'), P_sub=Pbs.astype('float32'),
                            P_tpl=Pt.astype('float32'), Y=Yt, M=Mt, S=St,
                            f=d['f'], e=d['e'], y=d['y'], pred=d['pred'],
                            lam=lam, lam_sub=np.array([lam_sub[1], lam_sub[2], lam_sub[3]]))
        return


if __name__ == '__main__':
    main()
