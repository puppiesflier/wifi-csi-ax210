"""用新数据训练的最优模型 (new_dual_ampdiff, train=新受试者1) 去预测旧数据。

核心问题: 同一个人的旧采集批次 (旧受试者1) 预测得准不准?
对照: 旧受试者2/3 (别人) + 新受试者1 (同人, 训练集) + 新受试者3 (别人, 测试集)

两种输入预处理口径:
  (a) 模型自带 prep (新受试者1 的 z-score)  <- 真实部署情况
  (b) 用目标受试者自己的 stand 文件 re-fit z-score
      (无标签, 等价于"开机站定几秒校准输入尺度"), 用来看尺度失配占多少
两部都只换 csi_mean/csi_std (及 prep_diff), 不动 mean_pose / 权重。
"""
import sys
import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402
from make_video_ax210 import load_model  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
OLD = T.DATA
CK = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'


def refit_prep(prep, recs):
    """用 recs 的 stand 文件 re-fit 输入 z-score (只换 csi_mean/std)."""
    stands = [r for r in recs if r['action'] == 'stand']
    if not stands:
        return None
    pr = T.fit_preprocessing(stands, feat=prep['feat'], norm=prep['norm'])
    p2 = dict(prep)
    p2['csi_mean'] = pr['csi_mean']
    p2['csi_std'] = pr['csi_std']
    p2['prep_diff'] = pr['prep_diff']
    return p2


def evaluate(model, prep, info, recs):
    ref = T.standing_ref_poses(recs)
    ds = T.SeqDataset(recs, prep, dual=info['dual'])
    ds.attach(prep)
    pred, y, mask = T.predict(model, ds, dual=info['dual'])
    act = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    subj = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])

    m = T.metric_summary(pred, y, mask)
    pa, pok = T.joint_angles(pred, mask)
    ta, tok = T.joint_angles(y, mask)
    ae, _ = T.angle_error(pa, pok, ta, tok)
    exc = T.excursion_metrics(pred, y, mask, ref, subj, action_labels=act)
    cal = T.self_calib_ref(pred, subj, act)
    excc = T.excursion_metrics(pred, y, mask, ref, subj, action_labels=act,
                                calib_ref=cal)
    base = np.repeat(prep['mean_pose'][None], len(y), 0)
    mb = T.metric_summary(base, y, mask)
    pb, pokb = T.joint_angles(base, mask)
    aeb, _ = T.angle_error(pb, pokb, ta, tok)
    by_act = {}
    for a in sorted(set(act.tolist())):
        i = act == a
        ma = T.metric_summary(pred[i], y[i], mask[i])
        by_act[a] = ma['pck20']
    return dict(n=m['n_windows'], pck=m['pck20'], mpjpe=m['mpjpe'], ang=ae,
                pck_base=mb['pck20'], mpjpe_base=mb['mpjpe'], ang_base=aeb,
                e1_self=excc.get('amp_ratio'), e2_self=excc.get('dir_cos'),
                e3=excc.get('pck20_active'), e4=excc.get('auroc'),
                by_act=by_act)


def main():
    recs_old = T.load_records(OLD)
    recs_new = T.load_records(NEW)
    groups = [
        ('旧-受试1 (同一人, 旧批次)', [r for r in recs_old if r['subject'] == 1]),
        ('旧-受试2 (别人, 旧批次)', [r for r in recs_old if r['subject'] == 2]),
        ('旧-受试3 (别人, 旧批次)', [r for r in recs_old if r['subject'] == 3]),
        ('新-受试1 (同人, 训练集)', [r for r in recs_new if r['subject'] == 1]),
        ('新-受试3 (别人, 测试集)', [r for r in recs_new if r['subject'] == 3]),
    ]

    model, prep, info, ck = load_model(CK)
    print('模型 %s  arch=%s dual=%s best_ep=%s' % (
        CK.rsplit('\\', 1)[-1], info['arch'], info['dual'], ck.get('best_epoch')))

    print('\n' + '=' * 118)
    print('(a) 模型自带 prep (新受试1 的 z-score)')
    print('=' * 118)
    print('%-26s %5s %8s %8s %8s %8s %8s %8s %8s %8s %8s'
          % ('组', '窗口', 'PCK@20', 'MPJPE', '角误差°', 'PCK基线', '角基线°',
             'E1自校', 'E2自校', 'E3活跃', 'E4自校'))
    res = {}
    for tag, recs in groups:
        r = evaluate(model, prep, info, recs)
        res[tag] = r
        print('%-26s %5d %8.4f %8.4f %8.1f %8.4f %8.1f %8.3f %8.3f %8.4f %8.3f'
              % (tag, r['n'], r['pck'], r['mpjpe'], r['ang'],
                 r['pck_base'], r['ang_base'], r['e1_self'], r['e2_self'],
                 r['e3'], r['e4']))

    print('\n' + '=' * 118)
    print('(b) 用目标组 stand 文件 re-fit 输入 z-score (无标签校准)')
    print('=' * 118)
    print('%-26s %5s %8s %8s %8s %8s %8s %8s %8s %8s'
          % ('组', '窗口', 'PCK@20', 'MPJPE', '角误差°', 'E1自校', 'E2自校',
             'E3活跃', 'E4自校', ''))
    for tag, recs in groups:
        p2 = refit_prep(prep, recs)
        if p2 is None:
            print('%-26s (缺 stand 文件)' % tag)
            continue
        r = evaluate(model, p2, info, recs)
        print('%-26s %5d %8.4f %8.4f %8.1f %8.3f %8.3f %8.4f %8.3f'
              % (tag, r['n'], r['pck'], r['mpjpe'], r['ang'],
                 r['e1_self'], r['e2_self'], r['e3'], r['e4']))

    print('\n' + '=' * 118)
    print('旧-受试1 逐动作 PCK@20 (a: 模型 prep / b: 目标 stand re-fit)')
    print('=' * 118)
    ra = res[groups[0][0]]
    p2 = refit_prep(prep, groups[0][1])
    rb = evaluate(model, p2, info, groups[0][1]) if p2 is not None else None
    for a in sorted(ra['by_act']):
        pb = rb['by_act'].get(a, float('nan')) if rb else float('nan')
        print('  %-22s %.4f   %.4f' % (T.ACTION_CN.get(a, a), ra['by_act'][a], pb))


if __name__ == '__main__':
    main()
