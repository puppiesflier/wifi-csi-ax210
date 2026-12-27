"""E4 组合评估: E2-B (加权 + delta_head) + E3 输入归一化 (只换 prep 的 z-score, 权重不动)。

对照: baseline (new_dual_ampdiff) vs E2-B (new_e2_delta)
     test 受试者3 准备三种 prep: 原 prep / stand-refit (部署合法) / all-refit (诊断上界)
输出: results/e4_combo.json
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T              # noqa: E402
from make_video_ax210 import load_model          # noqa: E402
from exp_e3_stand_znorm import refit_prep, evaluate, per_action_calib  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
MODELS = [('baseline_dual', r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'),
          ('E2-B_delta', r'D:\WiFi-CSI\results\wiflow_ax210_new_e2_delta')]
OUT = r'D:\WiFi-CSI\results\e4_combo.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    recs = T.load_records(NEW)
    rec3 = [r for r in recs if r['subject'] == 3]
    out = {}
    for tag, ck in MODELS:
        model, prep, info, _ = load_model(ck)
        print('\n' + '=' * 108)
        print('模型 %s (%s)' % (tag, ck.rsplit('\\', 1)[-1]))
        print('=' * 108)
        r_orig = evaluate(model, prep, info, rec3)
        p_stand = refit_prep(prep, rec3, mode='stand')
        p_all = refit_prep(prep, rec3, mode='all')
        r_stand = evaluate(model, p_stand, info, rec3) if p_stand is not None else None
        r_all = evaluate(model, p_all, info, rec3) if p_all is not None else None

        conds = [('原 prep (受试1统计)', r_orig),
                 ('E3 stand-refit', r_stand),
                 ('E3 all-refit', r_all)]
        print('  %-22s %10s %10s %10s %10s %10s %10s %10s'
              % ('条件', 'PCK@20', 'MPJPE', '角误差°', '自校E1', '自校E2', '自校E3', '自校E4'))
        row = {}
        for name, r in conds:
            if r is None:
                continue
            print('  %-22s %10.4f %10.4f %10.2f %10.3f %10.3f %10.3f %10.3f'
                  % (name, r['pck'], r['mpjpe'], r['ang'], r['e1c'],
                     r['e2c'], r['e3c'], r['e4c']))
            row[name] = {k: float(r[k]) for k in
                         ['n', 'pck', 'mpjpe', 'ang', 'e1c', 'e2c', 'e3c', 'e4c']}

        pa = per_action_calib(r_orig)
        pb = per_action_calib(r_stand) if r_stand is not None else None
        pc = per_action_calib(r_all) if r_all is not None else None
        print('\n  逐动作 (PCK / 自校E1):  原 -> stand-refit -> all-refit')
        for a in sorted(pa):
            def g(d, k):
                return d[a][k] if d else float('nan')
            print('  %-22s PCK %.3f -> %.3f -> %.3f | E1 %.3f -> %.3f -> %.3f'
                  % (T.ACTION_CN.get(a, a),
                     pa[a]['pck'], g(pb, 'pck'), g(pc, 'pck'),
                     pa[a]['e1'], g(pb, 'e1'), g(pc, 'e1')))
        row['per_action'] = {a: {k: {'orig': pa[a][k],
                                     'stand': (pb[a][k] if pb else None),
                                     'all': (pc[a][k] if pc else None)}
                                 for k in ['pck', 'mpjpe', 'e1', 'e2', 'e3']}
                             for a in sorted(pa)}
        out[tag] = row

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n结果 -> %s' % args.out)


if __name__ == '__main__':
    main()
