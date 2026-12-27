"""归档 Setting 1 v9 结果/日志/代码/视频到 U 盘 WiFlow论文材料 并更新索引."""
import os
import shutil
import time

U = 'U:/' + [d for d in os.listdir('U:/') if '论文' in d and len(d) == 10][0]
RES = r'D:\WiFi-CSI\results'
CODE = r'D:\WiFi-CSI\cv_csi'
DST = os.path.join(U, '04_分类与模板方案', 'Setting1_同人模板优化',
                   'v9_跨受试者合并p12与秩特征活跃头')
CODE_DST = os.path.join(U, '07_代码与模型', '核心训练与推理代码')
VID = os.path.join(U, '06_视频')
for d in (DST, CODE_DST, VID):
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


summary = os.path.join(RES, 'Setting1v9优化_结果摘要.md')
items_res = [
    'Setting1v9优化_结果摘要.md',
    'exp_setting1_v8_train.log', 'setting1_v8_active_cv.log',
    'exp_setting1_v8_action_cv_run.log', 'setting1_v8_action_cv_probs.npz',
    'setting1_v8_val_probs.npz', 'setting1_v8_test_probs.npz',
    'setting1_v8_final.log', 'setting1_v8_final_preds.npz',
    'exp_setting1_v9_action_cv.log', 'setting1_v9_action_cv_probs.npz',
    'exp_setting1_v9_pool_train.log', 'setting1_v9_val_probs.npz', 'setting1_v9_test_probs.npz',
    'setting1_v9_dec.log', 'setting1_v9_p12dec_preds.npz',
    'setting1_v9_final.log', 'setting1_v9_final_preds.npz',
    'setting1_v7_dec_v8.log', 'setting1_v7_dec_v9.log',
    'make_setting1_v9_demo_video.log',
]
items_code = [
    'exp_setting1_v8.py', 'exp_setting1_v9_action_cv.py', 'exp_setting1_v9_pool.py',
    'finalize_setting1_v9.py', 'eval_v8_probs.py', 'diag_v9_demo.py',
    'make_setting1_v9_demo_video.py', 'make_setting1_v4_v7_demo_videos.py',
]
ok = 0; fail = []
for n in items_res:
    s = os.path.join(RES, n)
    if not os.path.exists(s):
        print('missing', s); continue
    if cp(s, os.path.join(DST, n)):
        ok += 1
    else:
        fail.append(n)
for n in items_code:
    s = os.path.join(CODE, n)
    if not os.path.exists(s):
        print('missing', s); continue
    if cp(s, os.path.join(CODE_DST, n)):
        ok += 1
    else:
        fail.append(n)

# 视频 (v4/v7/v9 演示版)
for vn in ('WiFi姿态_Setting1_v4演示版_放宽门控.mp4',
           'WiFi姿态_Setting1_v7演示版_放宽门控.mp4',
           'WiFi姿态_Setting1_v9演示版_放宽门控.mp4'):
    s = os.path.join(RES, vn)
    if os.path.exists(s) and cp(s, os.path.join(VID, vn)):
        ok += 1
    else:
        fail.append(vn)
print('archive dir', DST)
print('copied', ok, 'failed', fail)

# ---------------- 更新总索引 ----------------
idx = os.path.join(U, '00_论文材料总览与索引.md')
with open(idx, 'r', encoding='utf-8') as fh:
    txt = fh.read()
v9_para = (
    '\n\n**v9 进一步优化（2026-12-23，`Setting1_同人模板优化/v9_跨受试者合并p12与秩特征活跃头/`）**：'
    '活跃头新增文件内逐维秩特征（df_z_rank 2304 维 = base 576 + 文件内中位数 delta 576 + 文件内 robust z 576 + rank 576），'
    'train+val 91 文件 3 折实例 CV 活跃 AUROC 0.7732(base)/0.7648(df)/0.7733(df_z)→**0.7903**，'
    'left_lift 0.337→0.571，测试整体活跃 AUROC 0.7433(v7)→**0.7531**（v6 为 0.7560，val 0.7679 略低于 v7 0.7801）；'
    '动作头改为**跨受试者合并训练 p12（受试者内标准化、类别均衡）与单受试者 p12 的 0.5/0.5 概率融合**，'
    '91 文件 CV 动作文件准确率 0.738→**0.762**、lr_walk 召回 4/7→**5/7 (71%)**、lie 0.62→0.75；'
    '测试两份 walk 文件仍误判 front_walk/right_turn（非 stand 文件动作 acc 0.733），但多类动作判定已修正（v9 单路解码窗口级 facc 0.663）。'
    '解码：p12_mean + τ_v4=0.30/τ_v9=0.15 + 门控 pa_v6 box21>0.70，val 选 v4/v7/v9 路径权重 **0.10/0.00/0.90**、A 组回归 λ=0。'
    'val PCK 0.8953(v7)→**0.8959**；test 653 窗：**PCK 0.9054 / MPJPE 0.0181 / 活跃角误差 17.97° / 全部角误差 6.90° / E1 0.573 / E3 0.561**'
    '（v7 最终 0.9033/0.0187/18.65°/6.38°/0.523/0.491）。逐受试者：s1 0.9215 / s2 0.8858 / s3 0.8923；'
    '逐动作 walk 0.843（仍为最大缺口，oracle 0.938）、lie 0.834、squat 0.836、sit 0.963、both_lift 0.955、right_lift 0.982、left_lift 0.957、left_turn 0.835。'
    '视频 `06_视频/WiFi姿态_Setting1_v9演示版_放宽门控.mp4`（演示模式：v9 活跃头高斯 k=31 门控阈值 0.70→0.08 + 去毛刺，动作判定/模板/权重同最终方案，非最终指标配置）。'
)
reps = [
    ('`v7_相对特征活跃头与全窗12类/` df_z 活跃头 + 全窗 p12 动作头 + 解码融合）',
     '`v7_相对特征活跃头与全窗12类/` df_z 活跃头 + 全窗 p12 动作头 + 解码融合、`v9_跨受试者合并p12与秩特征活跃头/` df_z_rank 活跃头 + 跨受试者合并 p12 融合）'),
    ('| `06_视频` | 3 段演示/对照视频 + A 组 file 同口径 17 段 + 跨人主模型测试集 36 段 | 附录/答辩演示 |',
     '| `06_视频` | 8 段演示/对照视频（含 v4/v7/v9 放宽门控演示版）+ A 组 file 同口径 17 段 + 跨人主模型测试集 36 段 | 附录/答辩演示 |'),
    ('Setting 1 v4 融合 **PCK 0.8984 / 角 19.46° / MPE 0.0195**，v7 进一步提升到 **PCK 0.9033 / 角 18.65° / MPE 0.0187**（v3 为 0.8654 / 22.48° / 0.0230；超基线）',
     'Setting 1 v4 融合 **PCK 0.8984 / 角 19.46° / MPE 0.0195**，v7 提升到 **PCK 0.9033 / 角 18.65° / MPE 0.0187**，v9 最终 **PCK 0.9054 / 角 17.97° / MPE 0.0181**（v3 为 0.8654 / 22.48° / 0.0230；超基线）'),
    ('图见 `05_图表/Setting1_v7_预测骨架图/` 与 `05_图表/Setting1v7优化_对比图.png`。',
     '图见 `05_图表/Setting1_v7_预测骨架图/` 与 `05_图表/Setting1v7优化_对比图.png`。' + v9_para),
]
for old, new in reps:
    if old in txt:
        txt = txt.replace(old, new)
    else:
        print('WARN index pattern not found:', old[:60])
with open(idx, 'w', encoding='utf-8') as fh:
    fh.write(txt)
print('updated index')

# ---------------- 更新视频清单 ----------------
vid_md = os.path.join(VID, '视频清单.md')
with open(vid_md, 'r', encoding='utf-8') as fh:
    vt = fh.read()
add = (
    '\n| `WiFi姿态_Setting1_v4演示版_放宽门控.mp4` | Setting 1 v4 最终方案演示版（放宽门控 thr 0.70→0.05，去毛刺/右抬手修正；明确标注演示模式·非最终指标配置） | 个体化方案演示（v4） |'
    '\n| `WiFi姿态_Setting1_v7演示版_放宽门控.mp4` | Setting 1 v7 最终方案演示版（df_z 活跃头门控 thr 0.70→0.08 + 去毛刺；演示模式·非最终指标配置） | 个体化方案演示（v7） |'
    '\n| `WiFi姿态_Setting1_v9演示版_放宽门控.mp4` | Setting 1 v9 最终方案演示版（跨受试者合并 p12 融合 + df_z_rank 活跃头门控 thr 0.70→0.08 + 去毛刺；动作判定/模板/权重同最终方案；演示模式·非最终指标配置） | 个体化方案演示（v9 最终版） |'
)
if 'WiFi姿态_Setting1_v9演示版_放宽门控.mp4' not in vt:
    if '| `lie_compare_summary.json` |' in vt:
        vt = vt.replace('| `lie_compare_summary.json` |',
                        add.strip('\n') + '\n| `lie_compare_summary.json` |', 1)
    else:
        vt = vt + add
    with open(vid_md, 'w', encoding='utf-8') as fh:
        fh.write(vt)
    print('updated video list')
else:
    print('video list already has v9')
