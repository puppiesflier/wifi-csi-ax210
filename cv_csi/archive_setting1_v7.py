"""归档 Setting 1 v7 结果/图/代码到 U 盘并更新索引."""
import os
import shutil
import time

U = 'U:/' + [d for d in os.listdir('U:/') if '论文' in d and len(d) == 10][0]
RES = r'D:\WiFi-CSI\results'
CODE = r'D:\WiFi-CSI\cv_csi'
DST = os.path.join(U, '04_分类与模板方案', 'Setting1_同人模板优化',
                   'v7_相对特征活跃头与全窗12类')
FIG = os.path.join(U, '05_图表', 'Setting1_v7_预测骨架图')
CODE_DST = os.path.join(U, '07_代码与模型', '核心训练与推理代码')
for d in (DST, FIG, CODE_DST):
    os.makedirs(d, exist_ok=True)


def cp(src, dst, retries=5):
    for _ in range(retries):
        try:
            shutil.copy2(src, dst)
            return True
        except PermissionError:
            time.sleep(1.5)
    print('FAILED copy', src)
    return False


summary = os.path.join(RES, 'Setting1v7优化_结果摘要.md')
cp(summary, os.path.join(DST, 'Setting1v7优化_结果摘要.md'))
items_res = [
    'setting1_v7_train_run.log', 'setting1_v7_active_feat.log', 'setting1_v7_active_grid_run.log',
    'setting1_v7_action_cv.log', 'setting1_v7_dec_v4.log', 'setting1_v7_dec_v7.log',
    'setting1_v7_final.log', 'diag_v7c.log',
    'setting1_v7_val_probs.npz', 'setting1_v7_test_probs.npz',
    'setting1_v4_p12dec_preds.npz', 'setting1_v7_p12dec_preds.npz',
    'setting1_v7_final_preds.npz', 'setting1_v7_final_tpl.npz',
    'Setting1v7优化_对比图.png', 'Setting1v7优化_结果摘要.md',
]
items_code = [
    'exp_setting1_v7.py', 'exp_setting1_v7_active.py', 'exp_setting1_v7_action_cv.py',
    'exp_setting1_v7_dec.py', 'finalize_setting1_v7.py', 'plot_setting1_v7_summary.py',
    'plot_setting1_preds.py', 'diag_v7_probs.py', 'diag_v7_test.py', 'diag_mix_gate.py',
    'diag_offline_auc.py', 'diag_p12.py', 'diag_p12_gate.py', 'diag_p12_ens.py',
    'diag_leftlift.py', 'diag_smooth_active.py',
]
ok = 0; fail = []
for n in items_res:
    s = os.path.join(RES, n)
    if not os.path.exists(s):
        print('missing', s); continue
    (ok := ok + 1) if cp(s, os.path.join(DST, n)) else fail.append(n)
for n in items_code:
    s = os.path.join(CODE, n)
    if not os.path.exists(s):
        print('missing', s); continue
    (ok := ok + 1) if cp(s, os.path.join(CODE_DST, n)) else fail.append(n)
fig_src = os.path.join(RES, 'setting1_v7_final_figs')
if os.path.isdir(fig_src):
    for f in os.listdir(fig_src):
        if cp(os.path.join(fig_src, f), os.path.join(FIG, f)):
            ok += 1
        else:
            fail.append(f)
else:
    print('fig dir missing', fig_src)
cp(os.path.join(RES, 'Setting1v7优化_对比图.png'),
   os.path.join(U, '05_图表', 'Setting1v7优化_对比图.png'))
print('copied', ok, 'failed', fail)

# ---------------- 更新总索引 ----------------
idx = os.path.join(U, '00_论文材料总览与索引.md')
with open(idx, 'r', encoding='utf-8') as fh:
    txt = fh.read()
v7_para = (
    '\n\n**v7 进一步优化（2026-12-22，`Setting1_同人模板优化/v7_相对特征活跃头与全窗12类/`）**：'
    '活跃检测改用 1728 维 df_z 特征（base 576 + 文件内中位数 delta 576 + 文件内 robust z 576），'
    '文件等总权重 + 3 seeds + 高斯平滑 k=31，val 活跃 AUROC 0.670→**0.780**（test 0.743，v6 为 0.756）；'
    '动作头改用全窗口训练的 12 类分类器 p12（含 stand，类别均衡），文件级动作准确率 val 0.704/test 0.663'
    '（原核心帧 11 类 p11 仅 ~0.52），替代 p11 做文件共识；解码用 p12 + 活跃门控 + 低置信度回退，'
    '两条概率路径（v4-p12 解码 / v7-p12 解码）在 val 选融合 w=0.40（λ=0）。'
    'test 653 窗：**PCK 0.9033 / MPJPE 0.0187 / 活跃角误差 18.65° / 全部角误差 6.38° / E1 0.523 / E3 0.491**'
    '（v4 最终 0.8984/0.0195/19.46°/7.20°/0.577/0.546；walk 0.830→0.838、lie 0.816→0.827、squat 0.832→0.837、sit 0.958→0.961）。'
    'walk 测试两份文件仍被判 front_walk/right_turn（train+val 3 折文件实例 CV：lr_walk 召回 4/7=57%，p12 动作准确率 0.738 vs p11 0.524），'
    'left_lift 两份测试文件活跃头仍塌缩（AUROC 0.196）；图见 `05_图表/Setting1_v7_预测骨架图/` 与 `05_图表/Setting1v7优化_对比图.png`。'
)
reps = [
    ('`v4_核心帧标签与rest模板/` 核心帧标签/模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 集成融合）',
     '`v4_核心帧标签与rest模板/` 核心帧标签/模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 集成融合、'
     '`v7_相对特征活跃头与全窗12类/` df_z 活跃头 + 全窗 p12 动作头 + 解码融合）'),
    ('v4 `Setting1_v4_最终预测骨架图/` 22 张）',
     'v4 `Setting1_v4_最终预测骨架图/` 22 张、v7 `Setting1_v7_预测骨架图/` 22 张）及 v7 对比图 `Setting1v7优化_对比图.png`'),
    ('与 `05_图表/Setting1v4优化_对比图.png`。', '与 `05_图表/Setting1v4优化_对比图.png`。' + v7_para),
    ('Setting 1 v4 融合 **PCK 0.8984 / 角 19.46° / MPE 0.0195**（v3 为 0.8654 / 22.48° / 0.0230；超基线）',
     'Setting 1 v4 融合 **PCK 0.8984 / 角 19.46° / MPE 0.0195**，v7 进一步提升到 **PCK 0.9033 / 角 18.65° / MPE 0.0187**（v3 为 0.8654 / 22.48° / 0.0230；超基线）'),
    ('下一步可尝试更强的动作/相位 CSI 分类器或更多受试者数据。',
     'v7 用 df_z 活跃头（val AUROC 0.780）与全窗 p12 动作头（文件动作 val 0.704/test 0.663）把 PCK 提到 0.9033 / 角 18.65°；'
     'walk 测试两份文件仍被误判 front_walk/right_turn（CV lr_walk 召回 57%），left_lift 活跃塌缩，下一步可尝试更强的动作/相位 CSI 分类器、跨采集实例归一化或更多受试者数据。'),
]
for old, new in reps:
    if old in txt:
        txt = txt.replace(old, new)
    else:
        print('WARN index pattern not found:', old[:50])
with open(idx, 'w', encoding='utf-8') as fh:
    fh.write(txt)
print('updated index')
