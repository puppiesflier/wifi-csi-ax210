# ESP32 实时动作识别 —— 部署包

## 这个包做什么

```
3 块 ESP32 -> 串口 -> CSI (240 维) -> 滑窗 -> 降级适配模型 -> 动作类别
```

输出格式:

```json
{"action": "left_hand_raise", "action_cn": "左侧抬", "confidence": 0.87,
 "raw_scores": {...}, "pose": [[x,y], ... 15 点]}
```

## 快速开始

```powershell
pip install -r requirements.txt

# 1. 先自检 (环境 / 权重 / 推理速度 / 串口)
python host/deploy_check.py --ckpt model/best_action.pth --check-serial

# 2. 启动实时服务
python host/action_server.py --ckpt model/best_action.pth --ports COM3 COM4 COM5
```

## 训练配置

| 项 | 值 |
|---|---|
| 输入维度 | 156 维 |
| 窗口 | ? 帧 |
| 回归目标 | ? |
| 动作类别 | 13 类 |
| 训练结果 | 动作准确率 0.2054 |

### 动作类别清单

| id | 名称 | 中文 |
|---|---|---|
| 0 | `still` | 静止 |
| 1 | `walk_fwd` | 前后走 |
| 2 | `walk_side` | 左右走 |
| 3 | `hand_left` | 左侧抬 |
| 4 | `hand_right` | 右侧抬 |
| 5 | `hand_lf` | 左前抬 |
| 6 | `hand_rf` | 右前抬 |
| 7 | `both_hands` | 抬双手 |
| 8 | `turn` | 转身 |
| 9 | `bend` | 弯腰 |
| 10 | `sit_stand` | 坐站 |
| 11 | `squat_stand` | 蹲站 |
| 12 | `lie_down` | 躺下起来 |

## 重要: 清洗掩码必须一致

模型权重里存了 `live_index`（活列索引）和 `clean_meta.dead_columns`（死列）。
**推理时必须用同一套掩码**——换了掩码就等于换了输入维度，模型直接失效。

```python
blob = torch.load('model/best_action.pth', weights_only=False)
live = blob['live_index']          # 直接用, 不要自己重算
x = csi_240[:, live]                # (T, 156)
```

死列是 ESP32 硬件固有的 DC/guard 子载波（每板索引 0 和 27~37），
**板子不变就不会变**，所以掩码是固定的。

## 现场部署注意

1. **板子位置要和训练时一致**——这是准确率的最大影响因素，不是模型问题。
2. **窗口要够长**——诊断显示 10 秒窗口比 1 秒窗口准确率高 70%。
3. **每块板都要读到**——串口读不到会静默产生全 0 帧（历史踩过的坑）。
4. **实时性**：单窗口 forward < 20ms，采集帧率 ~15fps，窗口 20~75 帧，
   每次推理有 1.3~5 秒余量，CPU 完全够。
