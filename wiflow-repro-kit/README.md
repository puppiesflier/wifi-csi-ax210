# WiFlow 复现包

> 作者：曲昌乐
> 日期：2026-11-14
> 上游仓库：<https://github.com/DY2434/WiFlow-WiFi-Pose-Estimation-with-Spatio-Temporal-Decoupling>

这个包包含重现我这边结果所需的一切：训练好的权重、上游代码补丁、数据清洗脚本、评估脚本。

---

## 快速开始

假设你已经：
- 克隆了上游仓库，路径记为 `$REPO`
- 下载并解压了 Kaggle 数据集，路径记为 `$DATA`（含 `csi_windows.npy` 等）

```bash
# 1. 打补丁（4 个文件）
cd $REPO
patch -p1 < /path/to/patches/upstream_fixes.patch

# 2. 清洗损坏窗口（原地修改，建议先备份）
python scripts/clean_nan.py $DATA
# 期望输出：zeroed 9072 corrupted windows，索引 350922..359999

# 3. 评估我的权重
python scripts/evaluate.py --data-dir $DATA \
    --checkpoint best_pose_model.pth \
    --out results/eval_mine.json
```

---

## ⚠️ 三个必须注意的点

### 1. 官方权重需要键名重映射

**上游发布的 `best_pose_model.pth` 不能直接用。** 它用的是重命名前的模块名：

```
发布权重:  att.*           final_conv.*
当前代码:  attention.*     decoder.*
```

如果直接 `model.load_state_dict(state_dict)` 会报错；如果用 `strict=False` 硬加载，**大量层不会被加载，结果不可信**。

我的 `evaluate.py` 里包含重映射逻辑：

```python
renames = {"att.": "attention.", "final_conv.": "decoder."}
state = {next((new + k[len(old):] for old, new in renames.items()
               if k.startswith(old)), k): v
         for k, v in state.items()}
```

**这也可能是你测出 50.8% 的原因**——建议检查一下你的加载方式。

此外，即使做了键名映射，官方权重在我这里也只有 **0.08% PCK@20**（详见下方"关于官方权重"）。

### 2. 数据清洗判据

`clean_nan.py` 的判据是**逐窗口扫描，命中任一即判损坏**：

```python
bad = (窗口内存在 NaN 或 Inf)
    | (窗口内 max|值| > 1.5)
```

**为什么用 1.5**：正常数据已归一化到 `[0,1]`，出现 1.5 以上的值只能来自数据损坏（实际观测到 3.4e38）。

**实测结果**：清零 **9,072 个窗口**，索引范围 `350922..359999`，对应原始文件 487–499。

> 如果你用别的阈值（比如只看 NaN），会漏掉 2 个坏窗口，结果会有微小差异。

### 3. 必须同时报均值姿态基线

**任何 PCK 数字单独报是没有意义的。**

固定输出所有样本的平均姿态，在同一测试集上就能得到：

| 方法 | PCK@20 | MPJPE |
|---|---|---|
| WiFlow（我的训练结果） | **96.23%** | 0.0085 |
| **均值姿态基线** | **75.46%** | 0.0262 |

模型只比基线高 **20.8 个百分点**。

`evaluate.py` 会同时输出这两个数字。

---

## 关于官方权重

我用上游发布的 `best_pose_model.pth` 实测：

| 指标 | 数值 |
|---|---|
| PCK@20 | **0.08%** |
| PCK@30 | 0.78% |
| PCK@50 | 15.42% |
| MPJPE | NaN（数据集含坏窗口） |

**你测到 50.8%，我测到 0.08%，差了很多倍。** 这可能来自：

- 键名重映射的处理方式不同
- 关键点归一化方式（发布权重似乎用了与发布数据集不同的归一化）
- 测试集划分不同
- PCK 的归一化基准不同

**建议你先确认这几点**，否则我们说的不是同一件事。

---

## 包内文件

```
wiflow-repro-kit/
├── README.md                  本文件
├── best_pose_model.pth        我训练的权重（96.23% PCK@20）
├── patches/
│   └── upstream_fixes.patch   对上游的 4 处修改
├── scripts/
│   ├── clean_nan.py           数据清洗（判据见上）
│   └── evaluate.py            评估（含均值基线）
└── results/
    ├── eval_full.json         完整测试集结果（54,000 窗口）
    ├── eval_clean.json        干净子集结果（52,560 窗口）
    ├── test_results_summary.csv
    └── training_history.png   训练曲线
```

---

## 补丁改了什么

共 4 个文件，6 处修改：

| 文件 | 修改 |
|---|---|
| `models/__init__.py` | 删除不存在的 `TemporalConvNet` 导入（否则整包 ImportError） |
| `run.py` | `--output_dir` 原本被硬编码覆盖，改为真正生效 |
| `run.py` | `--data_dir` 原本被忽略，改为真正生效 |
| `train.py` | 补上 `plot_training_history` 导入（原本训练完必 NameError） |
| `train.py` | 补上 `create_pose_animation_opencv` 定义（原本全仓库无此函数） |
| `visualization/pose_viz.py` | 补上 `SKELETON_CONNECTIONS` 等模块级常量 |

> 上游仓库的 issue #3（RuView 团队提交）列出了 6 处缺陷，
> 我修的是其中 4 处，另外 2 处（`train.py:399` 的 NameError、`cross_dataset_test` 的架构不匹配）本次未涉及。

---

## 我的实测结果

**环境**：RTX 5070 Laptop（8 GB），torch 2.11.0+cu128，50 epoch

**完整测试集（54,000 窗口）**：

| 指标 | 我的结果 | RuView 复现 | 论文 |
|---|---|---|---|
| PCK@10 | 89.72% | — | — |
| PCK@20 | **96.23%** | 96.09% | 97.25% |
| PCK@30 | 97.96% | 97.89% | 98.63% |
| PCK@40 | 98.71% | — | 99.16% |
| PCK@50 | 99.18% | 98.99% | 99.48% |
| MPJPE | 0.0085 | 0.0098 | 0.007 |

**干净子集（52,560 窗口，排除文件 487–499）**：PCK@20 = **96.77%**

> RuView 是提交在上游 issue #3 的第三方独立复现团队。

**评测口径说明**：以上为**随机文件划分**（seed 42，70/15/15）下的结果。
同一被试、同一动作会同时出现在训练集和测试集，该口径衡量拟合能力，**不代表跨被试泛化能力**。

---

## 关于 CPU 训练的建议

你提到只有 CPU，全量 50 epoch 要几十小时。几个可能的方向：

1. **减少 epoch**：我这边 50 epoch 中，验证指标在 **第 30 个 epoch 左右**基本收敛。可以先跑 20–30 个 epoch 看曲线
2. **用子集验证流程**：先取 10–20 个文件跑通端到端，确认补丁和清洗都生效，再上全量
3. **降 batch size 不代表更快**：CPU 上瓶颈在数据加载和 forward，减小 batch 反而降低效率
4. **考虑云 GPU**：Colab 免费档、AutoDL 等按小时租用，50 个 epoch 在这类 T4 上大约 3–5 小时

---

## 联系

有问题可以直接问我。如果发现数字对不上，请把你那边的评估脚本发我，一起看。
