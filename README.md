# WiFi-CSI 人体姿态与动作识别（AX210 + WiFlow Setting 1）

基于 AX210 网卡 + PicoScenes 采集的 192 维 WiFi CSI，复现并改造 WiFlow（原为 Intel 5300 / 540 维 CSI）的 CSI→人体姿态/动作流程。

## 目录结构（主要代码）

| 路径 | 内容 |
|---|---|
| `cv_csi/` | 核心训练/评估脚本（数据加载、AX210 encoder、回归、模板路线 v9、跨场次诊断、实时能量版等） |
| `doc/` | 数据、实验与部署文档 |
| `upstream/` | WiFlow 官方代码（参考/迁移来源；未入库，可单独 clone） |
| `wiflow-esp32/` | ESP32 采集固件源码与 host 端脚本（数据/训练输出未入库） |
| `deploy_action/` | 早期 ESP32 实时动作识别部署包（3×ESP32 串口 → 240 维 CSI → 13 类动作 + HTTP 服务），独立于 AX210 主线（权重未入库） |
| `wiflow-repro-kit/`, `wiflow-demo/`, `esp32-analysis/`, `采集交接包/` | 复现工具包、可视化与采集工具 |
| `cv_csi/test/` 等数据目录 | **未入库**（数据、权重、结果、视频均通过 .gitignore 排除） |

## 关键脚本对照：哪个是 v9、哪个是 A 组

> 数据、权重、结果未入库；脚本名与 `results/` 下的日志/JSON 同名，可一一对应。

### 分类→模板（主方案）v9 —— Setting 1 test PCK@20 **0.9054**

| 环节 | 脚本 | 本机产物（results/，未入库） |
|---|---|---|
| 核心帧定义 + 动作头/活跃头（v4） | `cv_csi/exp_setting1_v4.py` | `setting1_v4_p12dec_preds.npz`、`setting1_v4_tpl_trva.npz`、`setting1_v4_rest_trva.npz` |
| 文件内相对特征活跃头（v6，最终门控 thr=0.70） | `cv_csi/exp_setting1_v6.py` | 活跃门控 pa |
| 单受试者 p12（v7）；秩特征活跃头（v8，探索未采纳） | `cv_csi/exp_setting1_v7.py`、`cv_csi/exp_setting1_v8.py` | `setting1_v7_p12dec_preds.npz` 等 |
| 跨受试者 pooled p12（v9 的核心改动：0.10/0.90 融合） | `cv_csi/exp_setting1_v9_pool.py` | v9 pooled 概率 |
| v9 最终整合与评测（模板解码、τ=0.30/0.15、val 选参） | `cv_csi/finalize_setting1_v9.py` | `setting1_v9_final_preds.npz`、`setting1_v9_{val,test}_probs.npz` |
| 最终三面板对照视频 / 官方 17 文件 test 视频 | `cv_csi/make_setting1_final_video.py`、`cv_csi/make_setting1_v9_test_video.py` | `WiFi姿态_Setting1_*.mp4` |

### 回归（对照路线）A 组（初始版 boneonly）—— Setting 1 test PCK@20 **0.8131**（含 P0 后处理）

| 环节 | 脚本 / 命令 | 本机产物 |
|---|---|---|
| 训练 | `cv_csi/train_wiflow_pose_ax210.py --split file --arch native --dual --feat ampdiff --norm perlink --motion-weight 0.3 --bone-weight 0.2 --joint-weight 1.0 --epochs 60 --batch 64 --seed 42 --select combo` | `results/wiflow_ax210_new_file_boneonly/best_pose_model.pth` |
| 模型结构（AX210 encoder + WiFlow decoder） | `cv_csi/wiflow_ax210.py` | — |
| P0 后处理（时序平滑 k=7 + 遮挡侧对称补全，零重训） | `cv_csi/exp_setting1_A_postproc.py` | `setting1_A_group_postproc_{val,test}.npz` |
| 回归消融/迭代（A1/A2/A3/P1、融合、多 seed） | `cv_csi/exp_setting1_A_v2_ablation.py`、`exp_setting1_A_v2_eval.py`、`exp_setting1_A_v2_fusion.py`、`exp_setting1_A_v2_ensemble.py` | `wiflow_ax210_new_file_A1*`、`_P1*` 等 |

> `v9` 是“分类→模板”路线的最终版本；`A 组` 是回归路线的初始配方（`--bone-weight 0.2`）。A1（仅角度损失）/ P1（角度+时序）/ V10（模板探索）等均为消融或迭代版本，最终不采纳。

### 跨场次 / 姿态变化（论文“泛化边界”与实时粗粒度方案）

| 内容 | 脚本 |
|---|---|
| 跨场次基准：new_tata 训练的 A 组 → `tata`（另一天） | `cv_csi/exp_cross_session_bench.py` |
| 今晚 7 文件回归评估（E1 0.08~0.12） | `cv_csi/exp_test_session_reg.py` |
| 今晚 7 文件 v9 时间轴解码（旧 / 混合） | `cv_csi/exp_test_session_v9.py`、`cv_csi/exp_test_session_v9_mixed.py` |
| 多场次混合训练（196 文件，137/29/30 划分） | `cv_csi/exp_mixed_v9_split.py` |
| 合并走类（11 类） | `cv_csi/exp_v9_walk_merge.py` |
| 长文件时间轴解码验证（v9） | `cv_csi/exp_setting1_longfile_timeline.py` |
| 姿态变化 + 段时长：实时因果能量版 / 扫描 / 检测器 | `cv_csi/realtime_posture_change_energy.py`、`diag_posture_change_energy.py`、`diag_posture_change_sweep.py`、`exp_posture_change_detector.py` |

## 主要结果（Setting 1：同一批人、同场次、按文件随机 70/15/15）

- 分类→模板主方案 v9：test PCK@20 **0.9054** / MPJPE 0.0181 / 活跃关节角误差 17.97°
- 回归对照 A 组（含 P0 后处理）：test PCK@20 **0.8131** / MPJPE 0.0288 / 活跃关节角误差 23.64°
- 跨场次（同环境、不同晚上重采）会失效（回归 E1 0.55→0.10）：静态 CSI 指纹偏移（幅度分支 1.2~1.5σ，训练内正常波动 0.71；差分分支≈0）
- 实时粗粒度方案（仅 CSI 帧间差分能量，零训练、跨场次可用）：姿态变化检测 AUROC 0.716、段级 F1 0.613、段时长误差 5.5 s

## 说明

- 数据采集：AX210 + PicoScenes，192 维 CSI、20 fps，3 位受试者 × 12 动作 × 3 遍 = 108 文件（另有一批跨场次数据与连续录制测试）。
- 本仓库只包含源码与文档；数据、模型权重、结果与视频未提交。
