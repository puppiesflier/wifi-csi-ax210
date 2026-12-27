"""Setting 2 (LOSO 跨人) 主路线: 分类→模板 + 自校准 / 少样本 条件矩阵评估.

条件 (每折目标受试者 36 文件, 3 折均值±std):
    C0    纯跨人: 源平均 stand 统计标准化 + 跨人模板 + 跨人活跃头 (无任何目标数据)
    C1    自校准: 目标 stand 统计标准化 (stand-refit) + 跨人模板 + 门控阈值按目标 stand 段校准
    C1all 诊断上界: 目标全部文件统计标准化 (转导, 仅参考)
    C2a   1 个有标签 stand 文件: 目标 stand 模板/rest 替换跨人 rest
    C2b   1 stand + 1 动作文件 (轮换 12 动作): 该动作个人模板 + 目标 stand rest
    C3    每动作 1 次 (12 文件, 3 轮换): 全 12 类个人模板 + 目标 rest
    C4    每动作 2 次 (24 文件, 3 轮换): 同上 K=2
解码配置沿用 Setting 1 v9: box k=21, τ=0.15, gate thr=0.70 (不作目标调参; 另报阈值敏感性).
"""
import json
import os.path as osp
import re
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v10_action_cv as ACV  # noqa: E402


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label).astype(bool)
    o = np.argsort(score, kind='mergesort')
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'
CLASSES = sorted(['bend', 'both_lift', 'front_walk', 'left_and_right_walk', 'left_lift',
                  'left_turn', 'lie', 'right_lift', 'right_turn', 'sit', 'squat', 'stand'])
SI = CLASSES.index('stand')


def tpl_from_files(rs, REF_s, actions=CLASSES):
    """从一组文件 (同一受试者) 建 per-action 模板与 rest 模板; 缺失返回 None."""
    tpl, rest = {}, {}
    for a in actions:
        rr = [r for r in rs if r['action'] == a]
        kt, kr = [], []
        for r in rr:
            if a == 'stand':
                kt.append(r['kps'].mean(0)); kr.append(r['kps'].mean(0)); continue
            cm = V4.core_mask(r['kps'], REF_s, a)
            if cm.sum() >= 5:
                kt.append(r['kps'][cm].mean(0))
            nm = ~cm
            if nm.sum() >= 5:
                kr.append(r['kps'][nm].mean(0))
        tpl[a] = np.stack(kt).mean(0) if kt else None
        rest[a] = np.stack(kr).mean(0) if kr else None
    return tpl, rest


def merge_cross(tpls, rests):
    tpl, rest = {}, {}
    for a in CLASSES:
        ts = [t[a] for t in tpls if t.get(a) is not None]
        rs = [r[a] for r in rests if r.get(a) is not None]
        tpl[a] = np.mean(ts, 0) if ts else None
        rest[a] = np.mean(rs, 0) if rs else None
    return tpl, rest


def fill_fallback(tpl, rest, cross_tpl, cross_rest):
    out_t, out_r = {}, {}
    for a in CLASSES:
        out_t[a] = tpl[a] if tpl.get(a) is not None else cross_tpl[a]
        out_r[a] = rest[a] if rest.get(a) is not None else cross_rest[a]
    return out_t, out_r


def decode(z, tpl, rest, p12_key, pa_key, tau=0.15, thr=0.7, k=21):
    f, e = z['f'], z['e']
    p12 = z[p12_key].astype('float64'); pa = z[pa_key].astype('float64')
    p12s = np.empty_like(p12); pas = np.empty_like(pa)
    for fh in np.unique(f):
        ii = np.flatnonzero(f == fh)
        o = ii[np.argsort(e[ii])]
        p12s[o] = ACV.smooth_box(p12[o], k)
        pas[o] = ACV.smooth_box(pa[o][:, None], k)[:, 0]
    codes = np.zeros(len(f), dtype=int)
    for fh in np.unique(f):
        ii = np.flatnonzero(f == fh)
        sc = p12s[ii].mean(0); o = np.argsort(sc)[::-1]
        margin = sc[o[0]] - sc[o[1]]
        codes[ii] = int(o[0]) if margin >= tau else SI
    alpha = (pas > thr).astype('float32')
    tpl_arr = np.stack([tpl[a] for a in CLASSES]).astype('float32')
    rest_arr = np.stack([rest[a] for a in CLASSES]).astype('float32')
    P = alpha[:, None, None] * tpl_arr[codes] + (1 - alpha)[:, None, None] * rest_arr[codes]
    return P, codes, alpha, pas


def evaluate(z, P, codes, pa_s, rmap, REF, files_keep=None, sel_all=False):
    f, e, s, y = z['f'], z['e'], z['s'], z['y']
    sel = (e % 5 == 4) if not sel_all else np.ones(len(f), dtype=bool)
    if files_keep is not None:
        sel = sel & np.isin(f, np.array(list(files_keep), dtype=object))
    Y = np.stack([rmap[str(ff)]['kps'][int(ee)] for ff, ee in zip(f[sel], e[sel])]).astype('float32')
    M_ = np.stack([rmap[str(ff)]['label_mask'][int(ee)] for ff, ee in zip(f[sel], e[sel])])
    S = s[sel]
    r = M.eval_combined(P[sel], Y, M_, S, REF)
    # 文件级动作 acc (只算动作文件)
    ok = []
    for fh in np.unique(f[sel]):
        m = sel & (f == fh)
        gt = str(y[m][0])
        if gt == 'stand':
            continue
        ok.append(str(CLASSES[int(codes[m][0])]) == gt)
    r['facc'] = float(np.mean(ok)) if ok else float('nan')
    # 活跃 AUROC
    truth = []
    for ff, ee in zip(f[sel], e[sel]):
        rr = rmap[str(ff)]
        if rr['action'] == 'stand':
            truth.append(False); continue
        cm = V4.core_mask(rr['kps'], REF[rr['subject']], rr['action'])
        truth.append(bool(cm[int(ee)]))
    r['auroc'] = auroc(pa_s[sel], truth)
    r['n_win'] = int(sel.sum())
    return r


def fmt(tag, r):
    return ('%-26s n=%4d PCK %.4f MPE %.4f angA %5.1f angAll %5.1f E1 %.3f E3 %.3f facc %.3f AUROC %.3f' % (
        tag, r['n_win'], r['pck'], r['mpjpe'], r['ang'], r['ang_all'], r['e1'], r['e3'],
        r['facc'], r['auroc']))


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    rmap = {r['file']: r for r in recs}
    log = []
    summary = {}

    def lg(x=''):
        print(x, flush=True); log.append(x)

    for t in (1, 2, 3):
        z = {k: v for k, v in np.load(osp.join(RES, 'setting2_loso_fold%d.npz' % t),
                                      allow_pickle=True).items()}
        tgt = [r for r in recs if r['subject'] == t]
        src = [r for r in recs if r['subject'] != t]
        tgt_files = sorted(set(z['f'].tolist()))
        by_rep = {}
        for r in tgt:
            rep = int(re.search(r'(\d)\.npz$', r['file']).group(1))
            by_rep[(r['action'], rep)] = r['file']
        lg('\n================ Fold %d (目标受试者 %d, 36 文件) ================' % (t, t))

        # 跨人模板 (源受试者各自模板平均)
        tpls, rests = [], []
        for sj in sorted(set(r['subject'] for r in src)):
            rs = [r for r in src if r['subject'] == sj]
            tp, rest_p = tpl_from_files(rs, REF[sj])
            tpls.append(tp); rests.append(rest_p)
        cross_tpl, cross_rest = merge_cross(tpls, rests)
        # 跨人模板缺失兜底
        for a in CLASSES:
            if cross_tpl[a] is None:
                cross_tpl[a] = cross_rest.get('stand') or REF[t]
            if cross_rest[a] is None:
                cross_rest[a] = cross_rest.get('stand') or REF[t]

        fold_res = {}

        # ---- C0 / C1 / C1all ----
        for nm, pk, ak in (('C0', 'p12_c0', 'pa_c0'), ('C1', 'p12_c1', 'pa_c1'),
                           ('C1all', 'p12_c1all', 'pa_c1all')):
            P, codes, alpha, pas = decode(z, cross_tpl, cross_rest, pk, ak)
            r = evaluate(z, P, codes, pas, rmap, REF)
            fold_res[nm] = r
            lg(fmt(nm, r))
        # 阈值敏感性 (固定规则, 非目标调参)
        for thr in (0.5, 0.6, 0.8):
            P, codes, alpha, pas = decode(z, cross_tpl, cross_rest, 'p12_c1', 'pa_c1', thr=thr)
            r = evaluate(z, P, codes, pas, rmap, REF)
            lg(fmt('C1 thr=%.1f' % thr, r))
        # C1 门控阈值用目标 stand 段 (第一个 stand 文件前 100 帧) 校准
        stand_files = sorted([r['file'] for r in tgt if r['action'] == 'stand'])
        sf = stand_files[0]
        P, codes, alpha, pas = decode(z, cross_tpl, cross_rest, 'p12_c1', 'pa_c1')
        m_seg = (z['f'] == sf) & (z['e'] < 100)
        thr_cal = max(0.7, float(np.quantile(pas[m_seg], 0.95))) if m_seg.any() else 0.7
        P2, codes2, alpha2, pas2 = decode(z, cross_tpl, cross_rest, 'p12_c1', 'pa_c1', thr=thr_cal)
        r = evaluate(z, P2, codes2, pas2, rmap, REF)
        fold_res['C1_calib'] = r
        lg(fmt('C1 stand-cal thr=%.2f' % thr_cal, r))

        # ---- C2a: 1 个有标签 stand 文件 (3 轮换) ----
        for rot, sf_cal in enumerate(stand_files):
            r_cal = rmap[sf_cal]
            stand_pose = r_cal['kps'].mean(0)
            tpl = dict(cross_tpl); rest = dict(cross_rest)
            tpl['stand'] = stand_pose
            rest['stand'] = stand_pose
            for a in CLASSES:
                if a != 'lie':
                    rest[a] = stand_pose
            # 去掉校准文件后评估其余 35 文件
            keep = set(tgt_files) - {sf_cal}
            P, codes, alpha, pas = decode(z, tpl, rest, 'p12_c1', 'pa_c1')
            r = evaluate(z, P, codes, pas, rmap, REF, files_keep=keep)
            if rot == 0:
                fold_res['C2a'] = r; lg(fmt('C2a (1 stand file)', r))
        # C2a 消融: rest 全保留跨人, 只换 stand 模板
        sf_cal = stand_files[0]
        stand_pose = rmap[sf_cal]['kps'].mean(0)
        tpl = dict(cross_tpl); rest = dict(cross_rest)
        tpl['stand'] = stand_pose
        keep = set(tgt_files) - {sf_cal}
        P, codes, alpha, pas = decode(z, tpl, rest, 'p12_c1', 'pa_c1')
        r = evaluate(z, P, codes, pas, rmap, REF, files_keep=keep)
        lg(fmt('C2a-keeprest (1 stand)', r))

        # ---- C2b: 1 stand + 1 动作文件 (轮换 12 动作, rep1) ----
        rs_c2b = []
        for a in [x for x in CLASSES if x != 'stand']:
            af = sorted([r['file'] for r in tgt if r['action'] == a])[0]
            cal_files = [sf_cal, af]
            cal_recs = [rmap[x] for x in cal_files]
            tp, rest_p = tpl_from_files(cal_recs, REF[t])
            tpl, rest = fill_fallback(tp, rest_p, cross_tpl, cross_rest)
            stand_pose = rmap[sf_cal]['kps'].mean(0)
            tpl['stand'] = stand_pose
            for x in CLASSES:
                if x != 'lie' and rest.get(x) is None:
                    rest[x] = stand_pose
            # 非 lie 动作 rest 用目标 stand (更稳); lie 用校准文件 non-core 或跨人
            for x in CLASSES:
                if x == 'lie':
                    rest[x] = rest_p['lie'] if rest_p.get('lie') is not None else cross_rest['lie']
                elif x == 'stand':
                    rest[x] = stand_pose
                else:
                    rest[x] = stand_pose
            keep = set(tgt_files) - set(cal_files)
            P, codes, alpha, pas = decode(z, tpl, rest, 'p12_c1', 'pa_c1')
            r = evaluate(z, P, codes, pas, rmap, REF, files_keep=keep)
            rs_c2b.append(r)
        agg = {k: float(np.mean([x[k] for x in rs_c2b])) for k in rs_c2b[0]}
        fold_res['C2b'] = agg
        lg(fmt('C2b (1stand+1act, 12动作均值)', agg))

        # ---- C3 / C4: 每动作 1 / 2 次, 3 轮换 ----
        for K in (1, 2):
            rot_res = []
            for r_eval in (1, 2, 3):
                # 校准: 每动作取 K 个 rep; 评估: 剩下的 rep
                reps = [1, 2, 3]
                cal_reps = [x for x in reps if x != r_eval]
                if K == 1:
                    cal_reps = [r_eval]  # 1 个校准 -> 评估其余 2 个
                    eval_reps = [x for x in reps if x != r_eval]
                else:
                    eval_reps = [r_eval]  # 2 个校准 -> 评估 1 个
                cal_recs, eval_files = [], []
                for a in CLASSES:
                    for rep in cal_reps:
                        fn = by_rep.get((a, rep))
                        if fn is not None:
                            cal_recs.append(rmap[fn])
                    for rep in eval_reps:
                        fn = by_rep.get((a, rep))
                        if fn is not None:
                            eval_files.append(fn)
                tp, rest_p = tpl_from_files(cal_recs, REF[t])
                tpl, rest = fill_fallback(tp, rest_p, cross_tpl, cross_rest)
                stand_pose = tpl.get('stand')
                if stand_pose is None:
                    stand_pose = cross_tpl['stand']
                for x in CLASSES:
                    if x == 'lie':
                        rest[x] = rest_p['lie'] if rest_p.get('lie') is not None else cross_rest['lie']
                    else:
                        rest[x] = stand_pose
                P, codes, alpha, pas = decode(z, tpl, rest, 'p12_c1', 'pa_c1')
                r = evaluate(z, P, codes, pas, rmap, REF, files_keep=set(eval_files))
                rot_res.append(r)
            agg = {k: float(np.mean([x[k] for x in rot_res])) for k in rot_res[0]}
            sd = {k: float(np.std([x[k] for x in rot_res])) for k in rot_res[0]}
            fold_res['C%d' % (2 + K)] = agg
            lg(fmt('C%d (每动作%d次)' % (2 + K, K), agg))

        summary['fold%d' % t] = fold_res

    # 汇总 3 折均值
    lg('\n================ 三折均值 (mean ± std) ================')
    keys = ['C0', 'C1', 'C1_calib', 'C1all', 'C2a', 'C2b', 'C3', 'C4']
    for k in keys:
        vals = [summary['fold%d' % t][k] for t in (1, 2, 3)]
        row = '%-10s PCK %.4f±%.4f MPE %.4f±%.4f angA %5.1f±%.1f angAll %5.1f±%.1f E1 %.3f±%.3f E3 %.3f±%.3f facc %.3f±%.3f AUROC %.3f±%.3f' % (
            k,
            np.mean([v['pck'] for v in vals]), np.std([v['pck'] for v in vals]),
            np.mean([v['mpjpe'] for v in vals]), np.std([v['mpjpe'] for v in vals]),
            np.mean([v['ang'] for v in vals]), np.std([v['ang'] for v in vals]),
            np.mean([v['ang_all'] for v in vals]), np.std([v['ang_all'] for v in vals]),
            np.mean([v['e1'] for v in vals]), np.std([v['e1'] for v in vals]),
            np.mean([v['e3'] for v in vals]), np.std([v['e3'] for v in vals]),
            np.mean([v['facc'] for v in vals]), np.std([v['facc'] for v in vals]),
            np.mean([v['auroc'] for v in vals]), np.std([v['auroc'] for v in vals]))
        lg(row)
    with open(osp.join(RES, 'setting2_template_eval.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    with open(osp.join(RES, 'setting2_template_results.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
