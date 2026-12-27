"""汇总 LOSO (留一受试者交叉验证) 的多折结果。

为什么需要多折:
    只有 3 个受试者, 而跨人评估的方差主要由"换成哪个人"决定
    (实测: seen 受试者 E3 = 0.61~0.72, unseen E3 = 0.34)。
    单次划分 (只有受试者3 当 test) 的排名不稳, LOSO 三折才站得住。

目录命名约定: wiflow_ax210_<配置>_f<fold>
    同一配置的三折放在一起, 按配置名聚合。

用法:
    python summarize_loso.py [--root D:\\WiFi-CSI\\results]
"""
import argparse
import collections
import glob
import json
import os.path as osp
import re

ROOT = r"D:\WiFi-CSI\results"


def load(d):
    p = osp.join(d, 'metrics.json')
    if not osp.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def g(d, *keys, default=None):
    for k in keys:
        if d is None:
            return default
        d = d.get(k) if isinstance(d, dict) else None
    return d if d is not None else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    args = ap.parse_args()

    # 收集所有带 _f<fold> 后缀的目录
    groups = collections.defaultdict(dict)
    for d in sorted(glob.glob(osp.join(args.root, 'wiflow_ax210_*_f*'))):
        base = osp.basename(d)
        m = re.match(r'wiflow_ax210_(.+)_f(\d+)$', base)
        if not m:
            continue
        cfg, fold = m.group(1), int(m.group(2))
        mm = load(d)
        if mm is None:
            continue
        exc = mm.get('test_excursion', {})
        ps = mm.get('test_pose_semantics', {})
        groups[cfg][fold] = dict(
            dir=base,
            split=mm.get('split', ''),
            pck=g(mm, 'test_overall', 'pck20', default=float('nan')),
            mpjpe=g(mm, 'test_overall', 'mpjpe', default=float('nan')),
            e3=exc.get('pck20_active', float('nan')),
            e4=exc.get('auroc', float('nan')),
            e4c=mm.get('test_excursion_calib', {}).get('auroc', float('nan')),
            ang=ps.get('angle_err', float('nan')),
            sep=mm.get('test_action_separability', float('nan')),
            base_e3=g(mm, 'baseline_excursion', 'pck20_active', default=float('nan')),
            base_ang=ps.get('angle_err_base', float('nan')),
            ep=mm.get('best_epoch', 0),
        )

    if not groups:
        print("没有找到 LOSO 结果 (目录名需以 _f<fold> 结尾)")
        return

    print("=" * 110)
    print("LOSO 汇总 (三个受试者轮流当 test; 绝对分数低于两受试者训练的口径)")
    print("=" * 110)
    for cfg in sorted(groups):
        folds = groups[cfg]
        print("\n配置: %s   (完成 %d/3 折)" % (cfg, len(folds)))
        print("  %-5s %-34s %8s %8s %8s %8s %8s %8s"
              % ('fold', '划分', 'E3活跃', '基线E3', '角误差°', '可分', 'PCK@20', 'ep'))
        print("  " + "-" * 96)
        es3, eas, eang, esep = [], [], [], []
        for f in sorted(folds):
            r = folds[f]
            print("  %-5d %-34s %8.4f %8.4f %8.1f %8.3f %8.4f %8d"
                  % (f, r['split'][:34], r['e3'], r['base_e3'], r['ang'],
                     r['sep'], r['pck'], r['ep']))
            es3.append(r['e3'])
            eas.append(r['base_e3'])
            eang.append(r['ang'])
            esep.append(r['sep'])
        if len(es3) > 1:
            import statistics as st
            print("  %-40s %8.4f %8.4f %8.1f %8.3f"
                  % ('均值', st.mean(es3), st.mean(eas), st.mean(eang),
                     st.mean(esep)))
            print("  %-40s %8.4f %8s %8.1f %8s"
                  % ('标准差', st.pstdev(es3), '', st.pstdev(eang), ''))

    print()
    print("=" * 110)
    print("按三折平均 E3 排序")
    print("=" * 110)
    rows = []
    for cfg, folds in groups.items():
        if len(folds) < 2:
            continue
        es3 = [folds[f]['e3'] for f in sorted(folds)]
        eas = [folds[f]['base_e3'] for f in sorted(folds)]
        eang = [folds[f]['ang'] for f in sorted(folds)]
        esep = [folds[f]['sep'] for f in sorted(folds)]
        rows.append((cfg, sum(es3) / len(es3), sum(eas) / len(eas),
                     sum(eang) / len(eang), sum(esep) / len(esep),
                     len(es3)))
    print("%-28s %6s %9s %9s %10s %9s"
          % ('配置', '折数', 'E3均值', '基线E3', '角误差°', '可分'))
    print("-" * 110)
    for cfg, e3, be3, ang, sep, n in sorted(rows, key=lambda x: -x[1]):
        print("%-28s %6d %9.4f %9.4f %10.1f %9.3f"
              % (cfg, n, e3, be3, ang, sep))


if __name__ == '__main__':
    main()
