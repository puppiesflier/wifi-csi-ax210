"""按划分分组的最终对照表 —— 这才是能下结论的表。

为什么不能把所有实验混在一起排序:
    legacy 划分: train=受试1+2 (1787 窗口), val=受试1(seen),  基线E3=0.1218
    cross  划分: train=受试1   (1100 窗口), val=受试2(unseen), 基线E3=0.0957
    训练数据量和基线都不同, 绝对分数不可比。
    **必须用「相对各自基线的倍数」**, 且**只在同一划分内比较**。

要回答的核心问题:
    legacy 划分说「双分支最好」, cross 划分说「纯 amp 单分支最好」—— 哪个对?
    诊断 (diag_ax210_split_conclusion.py): cross 下 val(unseen) 与 test 的
    排序 r = 0.943, legacy 只有 0.068 ⇒ legacy 的排序是**选择效应**造成的假象。
"""
import glob
import json
import os.path as osp

ROOT = r"D:\WiFi-CSI\results"

GROUPS = {
    'legacy (train=受试1+2, val=受试1seen)': [
        'dual_motion_combo', 'dual_motion_exc', 'ampdiff_perlink',
        'native_ampdiff', 'amp_perlink', 'amp', 'ampdiff_plain',
        'natdualm_ampdiff', 'native_diff', 'diff_perlink', 'diff',
        'natdualm_diff', 'pose_native_ampdiff',
    ],
    'cross (train=受试1, val=受试2unseen)': [
        'x_amp', 'x_ampdiff_adapter', 'x_dual_ampdiff', 'x_native_ampdiff',
    ],
    'LOSO (三折, 每个受试者都当过 test)': [],
}


def load(tag):
    p = osp.join(ROOT, 'wiflow_ax210_' + tag, 'metrics.json')
    if not osp.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def row(tag):
    m = load(tag)
    if m is None:
        return None
    exc = m.get('test_excursion', {})
    ps = m.get('test_pose_semantics', {})
    e3 = exc.get('pck20_active')
    b3 = m.get('baseline_excursion', {}).get('pck20_active')
    if e3 is None or not b3:
        return None
    pck = m.get('test_overall', {}).get('pck20')
    mpjpe = m.get('test_overall', {}).get('mpjpe')
    bpck = m.get('test_mean_pose_baseline', {}).get('pck20')
    bmpjpe = m.get('test_mean_pose_baseline', {}).get('mpjpe')
    return dict(tag=tag, e3=e3, b3=b3, mult=e3 / b3,
                ang=ps.get('angle_err'), angb=ps.get('angle_err_base'),
                ang_all=ps.get('angle_err_all'),
                e2=exc.get('dir_cos'),
                e4=exc.get('auroc'), e4c=m.get('test_excursion_calib', {}).get('auroc'),
                sep=m.get('test_action_separability'),
                pck=pck, mpjpe=mpjpe, bpck=bpck, bmpjpe=bmpjpe,
                ep=m.get('best_epoch'))


print("=" * 104)
print("AX210 姿态复原 · 最终对照 (按划分分组, 组内用「相对基线的倍数」比较)")
print("=" * 104)

for title, tags in GROUPS.items():
    rows = [r for r in (row(t) for t in tags) if r]
    if not rows:
        continue
    print("\n### %s" % title)
    print("  %-24s %8s %8s %7s %9s %8s %7s %7s %8s"
          % ('实验', 'E3', '基线E3', '倍数', '角误差°', '角比', 'E2', '可分', 'PCK@20'))
    print("  " + "-" * 100)
    for r in sorted(rows, key=lambda x: -x['mult']):
        ab = (r['ang'] / r['angb']) if (r['ang'] and r['angb']) else float('nan')
        print("  %-24s %8.4f %8.4f %6.2fx %9.1f %8.2f %7.3f %7.3f %8.4f"
              % (r['tag'], r['e3'], r['b3'], r['mult'], r['ang'] or 0, ab,
                 r['e2'] or 0, r['sep'] or 0, r['pck'] or 0))

# ---- 结论对照 ----
print()
print("=" * 104)
print("核心对照: 同一个模型在两种划分下的表现")
print("=" * 104)
print("  %-22s %13s %13s %13s %13s"
      % ('实验', 'legacy E3倍数', 'cross E3倍数', 'cross PCK', 'cross MPJPE'))
print("  " + "-" * 80)
PAIRS = [
    ('amp', 'x_amp', '纯 amp 单分支'),
    ('ampdiff_perlink', 'x_ampdiff_adapter', 'ampdiff 单分支'),
    ('dual_motion_combo', 'x_dual_ampdiff', '双分支+辅助头'),
    ('native_ampdiff', 'x_native_ampdiff', 'native 单分支'),
]
for lt, ct, desc in PAIRS:
    a, b = row(lt), row(ct)
    if not a or not b:
        continue
    print("  %-22s %12.2fx %12.2fx %13.4f %13.4f"
          % (desc, a['mult'], b['mult'], b['pck'] or 0, b['mpjpe'] or 0))

print()
print("=" * 104)
print("各口径的架构排序 (cross 划分, test=受试者3)")
print("=" * 104)
cross_rows = [r for r in (row(t) for t in GROUPS['cross (train=受试1, val=受试2unseen)']) if r]
if cross_rows:
    for key, rev, name in (('pck', True, 'PCK@20 ↑ (基线离散1.06x) ✅'),
                           ('mpjpe', False, 'MPJPE ↓ (基线离散1.17x) ✅'),
                           ('ang_all', False, '全部角误差 ↓ (基线离散1.08x) ✅'),
                           ('ang', False, '活跃角误差 ↓ (用绝对阈值 ⚠)'),
                           ('mult', True, 'E3 ↑ (基线离散6.25x ⚠)')):
        vals = [(r['tag'], r[key]) for r in cross_rows if r[key] is not None]
        if not vals:
            continue
        s = sorted(vals, key=lambda x: -x[1] if rev else x[1])
        print("  %-32s %s" % (name, ' > '.join(t for t, _ in s)))
    print()
    print("  => 三个**基线可比**的口径 (PCK@20 / MPJPE / 全部角误差) 一致指向**双分支**。")
    print("     用绝对阈值的两个 (E3 / 活跃角误差) 因为基线跨人不可比, 排序不可信。")

print()
print("=" * 104)
print("两种划分给出的架构排序 (对比)")
print("=" * 104)
for title, tags in list(GROUPS.items())[:2]:
    rows = [r for r in (row(t) for t in tags) if r]
    if not rows:
        continue
    top = sorted(rows, key=lambda x: -x['mult'])[:3]
    print("  %-44s %s" % (title,
                            ' > '.join('%s(%.2fx)' % (r['tag'], r['mult'])
                                       for r in top)))
print()
print("  诊断结论: cross 划分下 val(unseen) 与 test 的排序 r = 0.943,")
print("            legacy 只有 0.068 —— legacy 不能用于选模型。")
print("            但两划分下「双分支 vs 单分支」的相对结论一致 (除 E3 口径)。")
