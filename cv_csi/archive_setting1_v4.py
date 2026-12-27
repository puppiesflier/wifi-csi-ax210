"""归档 Setting 1 v4 结果/图/代码到 U 盘并更新索引 (处理 U 盘偶发 PermissionError)."""
import os
import shutil
import time

U = 'U:/' + [d for d in os.listdir('U:/') if '论文' in d and len(d) == 10][0]
RES = r'D:\WiFi-CSI\results'
CODE = r'D:\WiFi-CSI\cv_csi'
DST = os.path.join(U, '04_分类与模板方案', 'Setting1_同人模板优化', 'v4_核心帧标签与rest模板')
FIG = os.path.join(U, '05_图表', 'Setting1_v4_最终预测骨架图')
CODE_DST = os.path.join(U, '07_代码与模型', '核心训练与推理代码')
for d in (DST, FIG, CODE_DST):
    os.makedirs(d, exist_ok=True)

SUMMARY = """# Setting 1 优化 v4（2026-12-22）：动作核心帧标签/模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 集成融合

> 协议：`--split file`（官方随机文件 70/15/15，seed=42），train 75 / val 16 / test 17 文件；test 653 窗（与回归 A 组同一测试集）；所有配置仅在 val 上选，test 只报告。
> 脚本：`07_代码与模型/核心训练与推理代码/exp_setting1_v4.py`、`exp_setting1_v4b.py`、`exp_setting1_v4c.py`、`exp_setting1_v5.py`、`exp_setting1_v6.py`、`finalize_setting1_v4.py`
> 原始产物：`D:\\WiFi-CSI\\results\\setting1_v4*`、`setting1_v5*`、`setting1_v6*`

## 1. 诊断发现（v3 剩余瓶颈的根因）

1. **lie 文件不是全程躺**：每个 lie 文件是「站立 → 躺下 → 起身 → 站立」的 9 秒过程，真正躺姿帧只占 15~25%；旧活跃定义 `max关节偏离(REF) > THR(0.044)` 在 lie 文件上几乎全为 1（lie 文件里的站姿相对受试者 REF 偏离 0.10~0.15，因为**lie 文件里的站姿是左右镜像的**：左右肩/肘/踝方位互换），导致：
   - 模板被约 80% 的站姿/过渡帧污染（旧 lie 模板距 REF 仅 0.06~0.08，新核心帧模板距 REF 0.14~0.17）；
   - 活跃分类器/11 类分类器把整份 lie 文件站姿帧当动作正样本训练；
   - 其他动作文件的站姿/过渡帧也都带动作标签进入 11 类训练。
2. **误差分解（v4 概率，test）**：预测活跃+预测动作 PCK 0.8714；真值活跃+预测动作 0.9107；预测活跃+真值动作 0.9045；两者真值（oracle）0.9443。活跃门控与文件级动作分类各约贡献 3.5~4 点误差。
3. **文件级动作共识准确率仅 ~0.52**（walk→front_walk、left_lift→right_lift、stand→x），核心帧动作帧级准确率 ~0.37（v4 MLP）/0.42（v5 时序 CNN）。
4. **活跃分类器 AUROC 仅 ~0.70**，最优 F1 阈值在 0.05~0.1，此前扫 0.3~0.7 会几乎从不触发。

## 2. 改动

### 2.1 动作核心帧（core-frame）标签与模板（v4）
- `core_mask`（只用姿态）：
  - lie：水平跨度 `|ankleR.x-nose.x|+|ankleL.x-nose.x| > 0.25` 且偏离 > 0.25；
  - 其他动作：`max关节偏离 > max(THR, 0.4 × 文件内最大偏离)`；
  - stand：全 0。
- **核心帧模板**：每个（受试者，动作）用训练文件核心帧均值（stand = stand 文件均值）。
- **动作 rest 模板**：每个（受试者，动作）用该动作训练文件**非核心帧**均值（lie 的 rest ≈ 镜像站姿）；推理时非活跃帧输出 rest 模板（安全模式：仅预测动作为 lie 时才用 lie 的 rest，其余用 stand rest；val 选 lie_only）。
- **训练标签**：活跃标签 = core_mask；11 类动作分类器只用核心帧训练。
- 离线 oracle（真值核心帧标签 + 核心帧模板 + 动作 rest 模板）：val PCK 0.8776→0.9201；**test PCK 0.9112→0.9458**（lie 0.629→0.861、squat 0.827→0.850、walk 0.920→0.938；angA 18.21°→13.17°）。

### 2.2 低置信度动作回退 + 配置扫描（v4b/v4c）
- 文件级聚合 p11（`pa_weight`：`sum(p11 × pa)` 归一化）定动作，并计算 top1-top2 置信边际 margin；
- **margin < tau 时整份文件回退 stand/rest 模板**；val 选 `agg=pa_weight, k=21, thr=0.7, tau=0.30, rest=lie_only`；
- v4 test：PCK 0.8714→**0.8941**（sit 0.870→0.946、walk 0.789→0.817、lie 0.797→0.815、squat 0.819→0.833）；
- 低阈值扫描（v4c，0.01~0.7）验证：val 仍选高阈值（PCK 主导、动作分类错误时用核心模板反而有害），低阈值提升 E1/E3 但降 PCK；文件内 pa 归一化（z/ratio/分位数）不提升活跃 AUROC（0.68→0.61~0.65），未采用。

### 2.3 时序分类器 v5（负结果）
- 双分支：4 层膨胀 Conv1d（192×T→逐帧）+ 576 维窗口统计 MLP，稠密监督（活跃 BCE 全帧 + 动作 CE 仅核心帧），3 seed 集成；权重见归档代码。
- 概率原始质量略好于 v4（test 活跃 AUROC 0.701→0.689 持平，核心帧动作准确率 0.368→0.418，squat 0.62→0.86），但 val 最优配置退化为保守回退（E1 0.037），test PCK 0.8071（walk 0.506）——**未采用**。

### 2.4 文件内相对特征 v6
- 特征 = 原始 576 维 + 相对同文件所有窗口特征中位数的 delta 576 维（1152 维），MLP/标签/模板同 v4；
- val 活跃 AUROC 0.670→**0.707**，test PCK 0.8823、angA 18.18°、E1 0.664、E3 0.568（动作幅度更好、PCK 略低）。

### 2.5 最终集成与融合（val 选）
- 模板预测集成：`P_tpl = 0.7×v4b + 0.3×v6`（val 扫 w：0.8667→0.8829）；
- 再与 A 组回归融合：`λ=0.05`（val 选，0.8830）；
- 全部权重/阈值来自 val（w、λ 扫描见 `setting1_v4_final.log` 与归档脚本），test 仅报告。

## 3. 结果（test 653 窗）

| 方法 | PCK@20 | MPJPE | 活跃角误差 | 全部角误差 | 自校 E1 | E3 活跃PCK |
|---|---|---|---|---|---|---|
| mean-pose 基线 | 0.8320 | 0.0301 | 34.23° | 11.39° | 0.000 | 0.159 |
| A 组回归 | 0.8080 | 0.0300 | 24.54° | 13.93° | 0.564 | 0.513 |
| v1 模板融合 | 0.8462 | 0.0252 | 23.96° | 10.94° | 0.510 | 0.448 |
| v3 模板 | 0.8609 | 0.0238 | 22.94° | 9.24° | 0.477 | 0.394 |
| v3 融合（逐受试者 λ） | 0.8654 | 0.0230 | 22.48° | 9.02° | 0.494 | 0.441 |
| v4 核心帧模板（无回退） | 0.8714 | 0.0229 | 19.16° | 8.69° | 0.627 | 0.504 |
| v4b 核心/rest 模板 + 低置信度回退 | 0.8941 | 0.0205 | 20.19° | 7.37° | 0.559 | 0.463 |
| v6 文件内相对特征 | 0.8823 | 0.0230 | 18.18° | 7.62° | 0.664 | 0.568 |
| **v4 最终（v4b+v6 集成 w=0.3，+A 组 λ=0.05）** | **0.8984** | **0.0195** | **19.46°** | **7.20°** | **0.577** | **0.546** |
| oracle（真值核心帧标签/模板 + 动作 rest） | 0.9458 | 0.0119 | 13.17° | 4.74° | 0.802 | 0.732 |

**val**（train75）：v4b 0.8667 → v6 0.8621 → 集成 w=0.3 0.8829 → +A λ=0.05 **0.8830**（MPJPE 0.0234）。

**逐受试者（v4 最终）**：s1 n=313 PCK 0.9139 / MPE 0.0171 / angA 19.81° / E1 0.293 / E3 0.167；s2 n=118 0.8732 / 0.0280 / 16.33° / 0.827 / 0.796；s3 n=222 0.8886 / 0.0188 / 21.33° / 0.243 / 0.302（v3：s2 0.7028/30.49°，**lie 修复使 s2 提升 +17 点**）。

**逐动作（v4 最终）**：

| 动作 | n | PCK | MPJPE | 活跃角误差 | E1 | E3 |
|---|---|---|---|---|---|---|
| both_lift | 99 | 0.954 | 0.0164 | 21.1° | 0.030 | 0.000 |
| left_and_right_walk | 166 | 0.830 | 0.0226 | 22.2° | 0.376 | 0.361 |
| left_lift | 75 | 0.949 | 0.0148 | 12.7° | 0.008 | 0.000 |
| left_turn | 21 | 0.845 | 0.0211 | 51.8° | 0.033 | 0.022 |
| lie | 85 | 0.816 | 0.0387 | 16.3° | 0.827 | 0.796 |
| right_lift | 33 | 0.980 | 0.0095 | 14.1° | 0.033 | 0.000 |
| sit | 66 | 0.958 | 0.0122 | 14.2° | 0.202 | 0.358 |
| squat | 54 | 0.832 | 0.0278 | 19.4° | 0.481 | 0.102 |
| stand | 54 | 1.000 | 0.0034 | — | — | — |

## 4. 结论与剩余问题

- **相对 v3 提升**：test PCK 0.8654→**0.8984**（+3.30 点；较 mean-pose +6.64、较 A 组 +9.04）；MPJPE 0.0230→0.0195；angA 22.48°→19.46°；angAll 9.02°→7.20°；E3 0.441→0.546；E1 0.494→0.577。**lie 0.590→0.816、squat 0.766→0.832、sit 0.932→0.958、subj2 0.703→0.873**；walk 0.880→0.830 略降（核心模板对行走相位不如旧平均模板，且仍被误判为 front_walk）。
- **多模板预研（未采用）**：每动作核心帧 k-means K=2/3/4 相位子模板，真值最近子模板 oracle test 0.9591/0.9652/0.9681（angA 8.3°）；但用 A 组回归预测选子模板 sel_ok 仅 0.26~0.47，K=2/3 test PCK 0.9401/0.9398 低于 K=1 的 0.9458；需要更可靠的相位/子动作 CSI 分类器才可用该上限。
- **剩余瓶颈**：(1) 文件级动作分类仍弱（walk 0.830 vs oracle 0.938，left_turn 小样本 angA 51.8°，stand 文件偶尔误判）；(2) 活跃检测 AUROC 仅 ~0.70，保守回退带来的 PCK 提升以 E1/E3 幅度为代价；(3) 距 K=1 oracle 0.9458 还有 4.7 点，距多模板 oracle 0.9652 有 6.7 点。

## 5. 本目录文件

- 日志：`setting1_v4_offline.log`（模板/oracle）、`setting1_v4_decode.log`（v4 配置扫描+test）、`setting1_v4b_scan.log`（回退/软门控扫描）、`setting1_v4c_scan_v4_v5.log`（低阈值扫描 v4/v5）、`setting1_v4c_scan_v6.log`、`setting1_v5_decode.log`、`setting1_v6_train_val.log/test.log`、`setting1_v4_final.log`
- 概率/模板：`setting1_v4_{val,test}_probs.npz`、`setting1_v4_tpl_{tr,trva}.npz`、`setting1_v4_rest_{tr,trva}.npz`、`setting1_v5_*`、`setting1_v6_*`
- 预测：`setting1_v4_preds.npz`、`setting1_v4b_preds.npz`、`setting1_v4b_blend_preds.npz`、`setting1_v6c_preds.npz`、`setting1_v4_ens_blend_preds.npz`、`setting1_v4_final_preds.npz` / `setting1_v4_final_tpl.npz`
- 图：`Setting1v4优化_对比图.png`；预测骨架图见 `05_图表/Setting1_v4_最终预测骨架图/`（逐文件四联 + 9 动作汇总 + 时间序列，22 张）
"""


def cp(src, dst, retries=5):
    for i in range(retries):
        try:
            shutil.copy2(src, dst)
            return True
        except PermissionError:
            time.sleep(1.5)
    print('FAILED copy', src)
    return False


dst_summary = os.path.join(DST, 'Setting1v4优化_结果摘要.md')
with open(dst_summary, 'w', encoding='utf-8') as fh:
    fh.write(SUMMARY)
print('wrote', dst_summary)

items = {
    RES: ['setting1_v4_offline.log', 'setting1_v4_train_val.log', 'setting1_v4_train_test.log',
          'setting1_v4_decode.log', 'setting1_v4b_scan.log', 'setting1_v4c_scan.log',
          'setting1_v4c_scan_v6.log', 'setting1_v5_decode.log', 'setting1_v5_train_val.log',
          'setting1_v5_train_test.log', 'setting1_v6_train_val.log', 'setting1_v6_train_test.log',
          'setting1_v4_final.log',
          'setting1_v4_tpl_tr.npz', 'setting1_v4_tpl_trva.npz',
          'setting1_v4_rest_tr.npz', 'setting1_v4_rest_trva.npz',
          'setting1_v4_val_probs.npz', 'setting1_v4_test_probs.npz',
          'setting1_v4_preds.npz', 'setting1_v4b_preds.npz', 'setting1_v4b_blend_preds.npz',
          'setting1_v5_val_probs.npz', 'setting1_v5_test_probs.npz', 'setting1_v5_preds.npz',
          'setting1_v6_val_probs.npz', 'setting1_v6_test_probs.npz', 'setting1_v6c_preds.npz',
          'setting1_v4_ens_blend_preds.npz', 'setting1_v4_final_preds.npz',
          'setting1_v4_final_tpl.npz', 'Setting1v4优化_对比图.png'],
    CODE: ['exp_setting1_v4.py', 'exp_setting1_v4b.py', 'exp_setting1_v4c.py',
           'exp_setting1_v5.py', 'exp_setting1_v6.py', 'finalize_setting1_v4.py',
           '_blend_v4b.py', '_blend_ens.py', '_make_v4b_preds.py',
           '_exp_v4_multitpl.py', '_exp_v4_multitpl_select.py',
           '_diag_v4_decomp.py', '_diag_v5_probs.py', '_diag_pa_norm.py',
           'plot_setting1_preds.py'],
}
ok = 0; fail = []
for src_dir, names in items.items():
    for n in names:
        s = os.path.join(src_dir, n)
        if not os.path.exists(s):
            print('missing', s); continue
        target_dir = DST if src_dir == RES else CODE_DST
        if src_dir == RES and n == 'setting1_v4c_scan.log':
            n_dst = 'setting1_v4c_scan_v4_v5.log'
        else:
            n_dst = n
        if cp(s, os.path.join(target_dir, n_dst)):
            ok += 1
        else:
            fail.append(n)
# 图
fig_src_dir = os.path.join(RES, 'setting1_v4_final_figs')
for f in os.listdir(fig_src_dir):
    if cp(os.path.join(fig_src_dir, f), os.path.join(FIG, f)):
        ok += 1
    else:
        fail.append(f)
cp(os.path.join(RES, 'Setting1v4优化_对比图.png'),
   os.path.join(U, '05_图表', 'Setting1v4优化_对比图.png'))
print('copied', ok, 'failed', fail)

# ---------------- 更新总索引 ----------------
idx = os.path.join(U, '00_论文材料总览与索引.md')
with open(idx, 'r', encoding='utf-8') as fh:
    txt = fh.read()

reps = [
    ('`v3_文件级动作共识/` 文件级动作共识 + 3 种子集成 + 逐受试者融合）',
     '`v3_文件级动作共识/`、`v4_核心帧标签与rest模板/` 核心帧标签/模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 集成融合）'),
    ('预测骨架图（v1 `Setting1_预测骨架图/` 22 张、v3 `Setting1_v3_预测骨架图/` 22 张）',
     '预测骨架图（v1 22 张、v3 22 张、v4 `Setting1_v4_最终预测骨架图/` 22 张）及 v4 对比图 `Setting1v4优化_对比图.png`'),
    ('剩余瓶颈在活跃检测与相似动作混淆（walk/squat/lie）。',
     '剩余瓶颈在活跃检测与相似动作混淆（walk/squat/lie）。**v4（核心帧标签/模板 + 动作 rest 模板 + 低置信度回退 + 与 v6 文件相对特征集成，val 选 w=0.3、λ=0.05）test 达 PCK 0.8984 / MPJPE 0.0195 / 活跃角误差 19.46° / 全部角误差 7.20° / E1 0.577 / E3 0.546**，lie 0.590→0.816、squat 0.766→0.832、subj2 0.703→0.873，oracle 0.9458。'),
    ('骨架图见 `05_图表/Setting1_v3_预测骨架图/`，对比图 `05_图表/Setting1v3优化_对比图.png`。',
     '骨架图见 `05_图表/Setting1_v3_预测骨架图/`，对比图 `05_图表/Setting1v3优化_对比图.png`。\n\n'
     '**v4 进一步优化（2026-12-22，`Setting1_同人模板优化/v4_核心帧标签与rest模板/`）**：诊断出 lie 文件是「站→躺→站」过程且其中站姿为左右镜像，旧活跃标签整文件为 1、模板被站姿污染；用姿态定义动作核心帧（lie 水平跨度+偏离，其余相对文件最大偏离 0.4 倍）重做活跃标签/核心帧模板/动作 rest 模板，训练只用核心帧；加入低置信度文件回退（margin<0.3 回退 stand/rest）；v6 文件内相对特征（原始 576+相对文件静息中位数 delta 576）提升活跃 AUROC 0.67→0.71；v4b 与 v6 集成（w=0.3，val 选）再与 A 组回归融合（λ=0.05，val 选）。test 653 窗：**PCK 0.8984 / MPJPE 0.0195 / 活跃角误差 19.46° / 全部角误差 7.20° / E1 0.577 / E3 0.546**（逐受试者 s1 0.9139 / s2 0.8732 / s3 0.8886；逐动作 lie 0.816、squat 0.832、sit 0.958、walk 0.830、both_lift 0.954、left_lift 0.949、right_lift 0.980、stand 1.000、left_turn 0.845）；oracle（真值核心帧标签/模板+rest）0.9458。时序混合 CNN v5（test 0.8071，val 选退化）、多模板相位子模板（oracle K=3 0.9652 但 A 组预测选子模板无效）与文件内 pa 归一化均未采用。图见 `05_图表/Setting1_v4_最终预测骨架图/` 与 `05_图表/Setting1v4优化_对比图.png`。'),
    ('同人 PCK 0.805 / 角 12.95° / E1 0.473；Setting 1 v3 融合 PCK 0.8654 / 角 22.48° / MPE 0.0230（超基线）',
     '同人 PCK 0.805 / 角 12.95° / E1 0.473；Setting 1 v4 融合 **PCK 0.8984 / 角 19.46° / MPE 0.0195**（v3 为 0.8654 / 22.48° / 0.0230；超基线）'),
    ('但受试者 2 的 lie（PCK 0.590）、squat（0.766）与 walk→right_turn 混淆仍存在，模板上界 0.9098 / 角 18.35°；下一步可尝试时序 CNN 分类器、预训练特征、多模板/相位模板。',
     'v4 已针对性修复 lie（0.590→0.816）、squat（0.766→0.832），最终 0.8984 / 角 19.46°，oracle 0.9458（多模板 oracle 0.9652）；剩余瓶颈为 walk 仍被误判（0.830 vs oracle 0.938）、文件级动作分类准确率 ~0.5、活跃 AUROC ~0.70；时序 CNN v5 与 A 组预测选相位子模板未成功，下一步可尝试更强的动作/相位 CSI 分类器或更多受试者数据。'),
]
for old, new in reps:
    if old in txt:
        txt = txt.replace(old, new)
    else:
        print('WARN index pattern not found:', old[:40])
with open(idx, 'w', encoding='utf-8') as fh:
    fh.write(txt)
print('updated index')
