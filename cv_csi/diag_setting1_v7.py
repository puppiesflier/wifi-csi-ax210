"""Setting 1 v7 诊断: walk 误判 + 活跃检测 AUROC 低 的失败模式分析."""
import os.path as osp
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import exp_setting1_template as M        # noqa: E402
import exp_setting1_v3 as V3             # noqa: E402
import exp_setting1_v4 as V4             # noqa: E402
import exp_setting1_v4b as V4B           # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def auroc(score, label):
    score = np.asarray(score, dtype='float64'); label = np.asarray(label).astype(bool)
    o = np.argsort(score)
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    # 平均秩处理并列
    s_sorted = score[o]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    M.ACT_MODE = 'max'; M.THR = 0.2 * 0.218
    recs = T.load_records(NEW)
    REF = T.standing_ref_poses(recs); M.REF = REF
    train, val, test = T.split_file_level(recs, seed=42)
    rmap = {r['file']: r for r in recs}
    print('record keys', list(recs[0].keys()))
    print('n recs', len(recs), 'train/val/test files', len(train), len(val), len(test))
    # 动作 x 受试者 x split 文件数
    for split_nm, rec in (('train', train), ('val', val), ('test', test)):
        c = Counter((r['subject'], r['action']) for r in rec)
        print('--', split_nm)
        acts = sorted(set(r['action'] for r in rec))
        for a in acts:
            print('  %-22s s1=%d s2=%d s3=%d  nframes=%d' % (
                a, c.get((1, a), 0), c.get((2, a), 0), c.get((3, a), 0),
                sum(len(r['kps']) for r in rec if r['action'] == a)))
    # all actions per subject
    for sj in (1, 2, 3):
        acts = sorted(set(r['action'] for r in recs if r['subject'] == sj))
        print('subj%d acts:' % sj, acts)
    print('global acts:', sorted(set(r['action'] for r in recs)))

    # 核心帧比例 per action
    print('\n== core_mask 比例 (per action) ==')
    for a in sorted(set(r['action'] for r in recs)):
        fr = []
        for r in recs:
            if r['action'] != a:
                continue
            cm = V4.core_mask(r['kps'], REF[r['subject']], a)
            fr.append(cm.mean())
        print('  %-22s mean %.3f min %.3f max %.3f' % (a, np.mean(fr), np.min(fr), np.max(fr)))

    # 活跃检测 AUROC (v4 / v6)
    for tag in ('v4', 'v6'):
        print('\n== %s active AUROC ==' % tag)
        for split_nm, pf in (('val', 'setting1_%s_val_probs.npz' % tag),
                             ('test', 'setting1_%s_test_probs.npz' % tag)):
            D = V3.load_probs(osp.join(RES, pf))
            act = D['actv'].astype(int); e = D['e']; y = D['y']; s = D['s']; f = D['f']
            # per window all / sel5 / core
            pa = np.zeros(len(f))
            for sj in (1, 2, 3):
                mk = (s == sj)
                pa[mk] = D['pa_%d' % sj]
            sel5 = (e % 5 == 4)
            print(' split %s n=%d pos=%d' % (split_nm, len(f), act.sum()))
            print('   AUROC all-window %.4f | sel5 %.4f' % (
                auroc(pa, act), auroc(pa[sel5], act[sel5])))
            # file level: mean pa vs file has any core
            fnames = np.unique(f)
            fs = []; fl = []
            for fh in fnames:
                m = (f == fh)
                fs.append(pa[m].mean()); fl.append(act[m].max())
            print('   file-level AUROC (mean pa vs is-action-file) %s' % (
                '%.4f' % auroc(fs, fl)))
            # per action AUROC
            for a in sorted(set(y.tolist())):
                m = (y == a)
                if act[m].sum() == 0:
                    print('   %-22s act=0 all' % a)
                elif act[m].sum() == m.sum():
                    print('   %-22s act=1 all, mean pa %.3f (sel5 %.3f)' % (
                        a, pa[m].mean(), pa[m & sel5].mean() if (m & sel5).any() else np.nan))
                else:
                    print('   %-22s pos %.2f AUROC %.3f mean pa(act) %.3f pa(rest) %.3f' % (
                        a, act[m].mean(), auroc(pa[m], act[m]),
                        pa[m & (act == 1)].mean(), pa[m & (act == 0)].mean()))
            if split_nm == 'test':
                print('   per-file (test):')
                for fh in sorted(fnames.tolist()):
                    m = (f == fh)
                    aa = act[m]; pp = pa[m]
                    print('     %-30s subj%d act=%s n=%3d pos=%.2f meanpa=%.3f sel5pa=%.3f' % (
                        fh, int(s[m][0]), str(y[m][0]), m.sum(), aa.mean(), pp.mean(),
                        pp[(e[m] % 5 == 4)].mean()))

    # walk 文件误判分析 (test, v4/v6 preds)
    for tag in ('v4b', 'v6c'):
        z = np.load(osp.join(RES, 'setting1_%s_preds.npz' % tag), allow_pickle=True)
        f = z['f']; e = z['e']; yy = z['y']; fp = z['file_pred']; act = z['active']
        print('\n== %s 预测 (test) ==' % tag)
        walk = [fh for fh in np.unique(f) if yy[f == fh][0] == 'left_and_right_walk']
        for fh in walk:
            m = (f == fh)
            print('  walk file %-30s n=%3d subj%d pred=%s active=%.2f' % (
                fh, m.sum(), int(z['S'][m][0]),
                Counter(fp[m].tolist()).most_common(3), act[m].mean()))
            print('    active_gt=%.2f  file_pred distinct=%s' % (
                None, np.unique(fp[m])))
        # 全 test 文件预测对照
        print('  all test files:')
        for fh in sorted(np.unique(f).tolist()):
            m = (f == fh)
            print('    %-30s subj%d gt=%-22s pred=%s act=%.2f' % (
                fh, int(z['S'][m][0]), str(yy[m][0]),
                [x[0] for x in Counter(fp[m].tolist()).most_common(2)], act[m].mean()))


if __name__ == '__main__':
    main()
