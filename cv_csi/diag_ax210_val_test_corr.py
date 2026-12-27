"""诊断: val 上的指标能不能预测 test 上的表现?

动机:
    pose_native_ampdiff 和 native_ampdiff 是**完全相同的配置**
    (--arch native --feat ampdiff --norm perlink), 只差 --select:
        pose  选了 ep51 -> test E3 = 0.2927
        combo 选了 ep53 -> test E3 = 0.3427
    同一份 val 曲线, 选了差 2 个 epoch, test 就差了 17%。
    => 要么 val->test 的对应关系本身很弱, 要么 E3 在 epoch 间噪声很大。

做法:
    对每个实验, 取出 history.csv 里所有 epoch 的 val 指标,
    跟「用该实验的最终权重算出的 test 指标」比较没有意义 (只有一个 test 值)。
    真正的检验: **在同一个实验内**, val 指标随 epoch 的变化 vs
    test 指标 —— 需要每个 epoch 都存权重才能做, 太贵。

    折中做法 (本脚本):
    A. 统计每个实验里 val 指标在**最后 20 个 epoch** 的波动幅度 (噪声水平)
    B. 看不同实验之间, val 最佳值 与 test 值 的相关性 (跨实验比较)
    C. 关键: 同一配置不同 select 的对照 (如果有多组)

如果 (A) 显示 val 指标在后期 epoch 的波动 < 选模型带来的 test 差异,
说明问题不是"选哪个 epoch", 而是 **test 本身跨人评估方差很大**。
"""
import csv
import glob
import json
import os.path as osp
import sys

import numpy as np

ROOT = r"D:\WiFi-CSI\results"


def main():
    rows = []
    for d in sorted(glob.glob(osp.join(ROOT, 'wiflow_ax210_*'))):
        h = osp.join(d, 'history.csv')
        m = osp.join(d, 'metrics.json')
        if not (osp.exists(h) and osp.exists(m)):
            continue
        try:
            hist = list(csv.DictReader(open(h, encoding='utf-8-sig')))
            mm = json.load(open(m, encoding='utf-8'))
        except Exception:
            continue
        if not hist:
            continue
        def col(name):
            out = []
            for r in hist:
                try:
                    out.append(float(r.get(name, 'nan')))
                except (TypeError, ValueError):
                    out.append(float('nan'))
            return np.array(out)
        exc = col('val_pck_active')
        ang = col('val_angle_err')
        if np.isnan(exc).all():
            continue
        last = exc[~np.isnan(exc)][-20:] if (~np.isnan(exc)).any() else np.array([])
        rows.append(dict(
            name=osp.basename(d).replace('wiflow_ax210_', ''),
            n_ep=len(hist),
            val_exc_best=np.nanmax(exc),
            val_exc_last20_min=last.min() if last.size else np.nan,
            val_exc_last20_max=last.max() if last.size else np.nan,
            val_exc_last20_rng=(last.max() - last.min()) if last.size else np.nan,
            val_ang_best=(np.nanmin(ang) if (~np.isnan(ang)).any() else np.nan),
            val_ang_last20_rng=(np.nanmax(ang[-20:]) - np.nanmin(ang[-20:]))
            if (~np.isnan(ang)).any() else np.nan,
            test_e3=mm.get('test_excursion', {}).get('pck20_active', np.nan),
            test_ang=mm.get('test_pose_semantics', {}).get('angle_err', np.nan),
            select=mm.get('select', '?'),
            best_ep=mm.get('best_epoch', 0),
        ))

    if not rows:
        print("没有可用的 history.csv")
        return

    print("=" * 116)
    print("A. val 指标在最后 20 个 epoch 的波动 (选模型噪声)")
    print("=" * 116)
    print("%-24s %5s %6s %-22s %10s %10s %10s"
          % ('实验', 'ep数', '选法', 'val E3 最后20ep范围', 'best', 'min', 'max'))
    print("-" * 116)
    for r in sorted(rows, key=lambda x: -x['val_exc_best']):
        print("%-24s %5d %6s %-22s %10.4f %10.4f %10.4f"
              % (r['name'], r['n_ep'], r['select'],
                 "[%.4f, %.4f]" % (r['val_exc_last20_min'],
                                  r['val_exc_last20_max']),
                 r['val_exc_best'], r['val_exc_last20_min'],
                 r['val_exc_last20_max']))

    print()
    print("=" * 116)
    print("B. 跨实验: val 最优 E3 与 test E3 的相关性")
    print("=" * 116)
    v = np.array([r['val_exc_best'] for r in rows])
    t = np.array([r['test_e3'] for r in rows])
    ok = np.isfinite(v) & np.isfinite(t)
    if ok.sum() > 3:
        print("  Pearson r  = %.3f  (n=%d)" % (np.corrcoef(v[ok], t[ok])[0, 1], ok.sum()))
        s = np.array([np.argsort(np.argsort(v[ok])), np.argsort(np.argsort(t[ok]))])
        print("  Spearman   = %.3f" % np.corrcoef(s[0], s[1])[0, 1])
        print("  (强正相关 => val 能可靠选模型; 接近 0 => val 选不出 best)")

    print()
    print("=" * 116)
    print("C. 同一配置不同 select 的对照 (最关键)")
    print("=" * 116)
    # 按 (feat, arch, dual) 归组
    groups = {}
    for r in rows:
        try:
            mm = json.load(open(osp.join(ROOT, 'wiflow_ax210_' + r['name'],
                                         'metrics.json'), encoding='utf-8'))
        except Exception:
            continue
        key = (mm.get('feat'), mm.get('arch', 'adapter'), bool(mm.get('dual')),
               mm.get('motion_weight', 0))
        groups.setdefault(key, []).append(r)
    for key, sub in groups.items():
        if len(sub) < 2:
            continue
        print("  配置 feat=%s arch=%s dual=%s mw=%s:" % key)
        for r in sub:
            print("    %-26s select=%-6s best_ep=%-3d val E3=%.4f -> test E3=%.4f  "
                  "角误差 %.1f°"
                  % (r['name'], r['select'], r['best_ep'], r['val_exc_best'],
                     r['test_e3'], r['test_ang']))

    print()
    print("=" * 116)
    print("D. test E3 的跨实验离散度 (跨人评估本身的方差)")
    print("=" * 116)
    tt = t[np.isfinite(t)]
    print("  test E3: 均值 %.4f  标准差 %.4f  极差 %.4f (min %.4f max %.4f)"
          % (tt.mean(), tt.std(), tt.max() - tt.min(), tt.min(), tt.max()))
    print("  => 选模型带来的差异 (0.2927 vs 0.3427 = 0.05) 与跨实验离散度相比, "
          "属于%s级别" % ("同一量级" if 0.05 < tt.std() else "更小"))


if __name__ == '__main__':
    main()
