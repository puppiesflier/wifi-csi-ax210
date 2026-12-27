# wiflow-esp32 —— ESP32 侧完整工作区

> 整合日期：2026-11-21
> 来源：曲昌乐交接包 `wiflow交接包\wiflow`（`01-cv采集` + `02-csi固件`）
> 定位：**ESP32 硬件侧的"采集 + 数据落地"层**，与 `wiflow-repro`（模型侧）配套。

---

## 一、这个目录是什么

一句话：**这是把曲昌乐交接的 ESP32 硬件链路，接进我们自己的官方同构数据管线之后，形成的完整可运行工作区。**

整合后的分工：

```
┌──────────────────────────────────────────────────────────────┐
│  wiflow-esp32/          ← 本目录：硬件 + 采集 + 数据落地    │
│                                                              │
│  firmware/     ESP32 固件源码（idf-csi 可用 / legacy 废弃）  │
│  host/         采集服务端 + 浏览器端（同步采 CSI 与骨架）    │
│  data/         采集产出（npz）                              │
│  prep/         ★ 转换后的官方同构数据（可直接喂模型）        │
└──────────────────────────┬───────────────────────────────────┘
                           │  esp32_npz_adapter.py
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  wiflow-repro/repo/   ← 模型侧：dataset.py / train / 模型    │
│  PreprocessedCSIKeypointsDataset 零改动消费 prep/            │
└──────────────────────────┬───────────────────────────────────┘
                           ▼
                      训练 / 评估 / 可视化
```

**关键点**：`prep/` 的输出格式与官方数据集 `archive/preprocessed_csi_data/` **完全同构**，
所以现有的 `dataset.py`、`train.py`、`train_esp32.py` 都不用改。

---

## 二、目录结构

```
D:\WiFi-CSI\wiflow-esp32\
│
├── firmware/                          【来自交接包；已修 4 个 IDF v5.x 不兼容 bug】
│   ├── idf-csi/                       ★ 唯一可用固件（ESP-IDF，仅源码）
│   │   ├── CMakeLists.txt
│   │   ├── sdkconfig.defaults         ★ 已锁 CONFIG_IDF_TARGET="esp32s3"
│   │   └── main/
│   │       ├── CMakeLists.txt         ★ 已修 -D 凭据不转发
│   │       └── main.c                ★ 广播地址改为运行时推导 + 修 2 处 IDF v5.x API
│   ├── legacy/                        ✗ Arduino 版，已知作废（仅参考）
│   │   ├── csi_mesh/                  ← 发的是重复占位数据，禁止使用
│   │   ├── csi_collector/
│   │   ├── csi_diag/
│   │   └── csi_rawdump/
│   ├── WINDOWS_烧录指南.md            ★ Windows 编译烧录完整步骤（含编译慢的根因分析）
│   ├── 板子如何连上路由器.md          ★ 连接机制详解（原理 + 排查）
│   ├── preflight_check.ps1            ★ 烧录前环境自检脚本
│   ├── _build_test.ps1                ★ 一键编译（处理了所有环境坑）
│   └── _compile_main.py               ★ 单独验 main.c + 凭据转发
│
├── host/                              【来自交接包；已修 2 个 Windows 专属 bug】
│   ├── cv_collect.py                  ★ 采集服务端（串口 + HTTPS + 标定）
│   │                                     ← 已修: 串口探测写死 /dev/ttyACM*，
│   │                                        且需排除蓝牙虚拟串口(BTHENUM)
│   ├── cv_collect.html                ★ 浏览器端（MediaPipe 提骨架）
│   │                                     ← 已修: 静态 import 失败导致按钮点不动
│   ├── run_collect.ps1                ★ Windows 一键启动
│   └── docs/
│       └── CV采集说明.md              ★ 完整用法与踩坑记录
│
├── data/                              【来自交接包，未改动】
│   ├── cv/                            6 个 npz（质量参差，见 §五）
│   │   ├── cv_20261119_193131.npz     ✗ CSI 全重复帧
│   │   ├── cv_20261119_194124.npz     ✓ CSI 有效 + 标定正确
│   │   ├── cv_20261119_194126.npz     ✗ 仅 6 帧
│   │   ├── cv_20261119_202041.npz     ⚠ 标定用旧算法（躯干 0.103）
│   │   ├── cv_20261119_204738.npz     ✗ 仅 18 帧
│   │   └── cv_20261119_205745.npz     ⚠ 仅 40 帧
│   └── actions/still/                 动作分类用（still 一类）
│
├── prep/                              ★ 我们新增：官方同构数据
│   ├── csi_windows.npy                (108, 177, 20) float32
│   ├── all_keypoints.npy              (108, 15, 2)   float32
│   ├── window_info.npz                window_to_file / window_to_frame
│   ├── file_info.npz                  file_ids / keypoints_files / window_ranges
│   ├── config.npz                     window_size=20, stride=20
│   ├── metadata.npz                   total_frames / keypoint_scale=1000.0
│   ├── file_mappings.pkl              {npz: {start_idx, end_idx, ...}}
│   └── adapter_meta.json              每个 npz 的详细元信息
│
└── demo/                              ★ 我们新增：模型行为演示页
    ├── gui/
    │   ├── index.html                 演示页面（骨架动画 + 指标）
    │   ├── server.py                  http 服务（仅标准库）
    │   ├── make_preview.py            ★已修：输出格式对齐上游 save_all_predictions
    │   ├── run_demo.ps1               ★新增：Windows 一键启动
    │   └── run_demo.sh                （Linux 版，原样保留）
    ├── upstream/                      demo 依赖的 dataset.py + models/
    └── out/
        ├── test_predictions.csv       300 帧真值+预测（已生成）
        └── test_results_summary.csv   汇总指标
```

---

## 三、数据落地：从 npz 到官方同构格式

### 3.1 为什么需要适配器

交接包的数据是 **npz**，我们的管线读的是 **CSV**。两者内容其实完全对应：

| 概念 | CSV 路线（`esp32_pipeline.py`） | npz 路线（本适配器） |
|---|---|---|
| 原始 CSI | `seq,nsub,rssi,real...,imag...` | `csi` (N,240) 幅度 |
| 姿态标签 | 行尾 `kp0_x,kp0_y,...` | `kps` (N,15,2) |
| 可见度 | ❌ 无 | `vis` (N,15) |
| 帧号 | `seq` 列 | `ts` 列 |
| RSSI | `rssi` 列 | `rssi` (N,3) |
| 元信息 | ❌ 无 | `meta` JSON |

**但两边输出的是同一套官方格式文件**，下游完全一致。

### 3.2 适配器做了哪三处修正（关键）

交接包的 npz **不能直接喂模型**，有三个必须修的问题：

#### ① CSI 未归一化 —— 必须修

| | 范围 | 均值 |
|---|---|---|
| 官方 `csi_windows.npy` | [0.0347, 0.9991] | 0.549 |
| 交接包 npz `csi` | [0.000, 35.847] | 11.05 |

官方是**逐子载波 min-max 后存盘**的，npz 是**原始幅度**。
不归一化直接喂模型，官方权重的 BatchNorm 统计量完全对不上。
→ 适配器按**整段（一个文件）逐子载波 min-max**，与官方口径一致。

#### ② 39/240 维是死列 —— 必须修

```
跨 6 个文件统一检测: 18 维恒定
  其中落在真实 64 子载波内的死列 15 个:
  板0: 0, 27, 29, 31, 33      板1: 80, 107, 109, 111, 113      板2: 160, 187, 189, 191, 193
```

ESP32 的部分 LLTF 子载波是恒定的（另 3 个恒定列落在 tile 冗余区）。
常量列会让 BatchNorm 除以 0 得 NaN。
→ 适配器**跨所有文件统一检测**死列并剔除。

> **为什么必须"跨文件统一"**：死列是逐文件检测的，不同录制里死的子载波可能不同。
> 若各文件各自剔除，拼接时会维度不一致（实测出现 183 vs 156 的冲突）。
> 官方契约要求所有窗口同维，所以死列集合必须全局统一。

#### ③ tile 冗余 —— 顺手去掉

交接包的 `resample_64_to_80` 是把 64 个真实子载波**复制**到 80（`[0:64] + [0:16]`），
目的只是凑 `groups=20`。代价是：
- 16/80 维是纯冗余（无新信息）
- 破坏相邻子载波相关结构（实测活子载波相邻相关仅 **0.393**，官方块内 0.849）

我们的 `models/tcn.py` 已用 `auto_groups()` 按 gcd 自动推导分组数，
**64 维直接可用，不需要任何重采样**。
→ 适配器只保留真实测到的 64 个子载波/板，最终 **177 维**（3×64 − 15 死列）。

### 3.3 标签口径（这块交接包做对了）

| 项 | 官方 | 交接包 | 一致？ |
|---|---|---|---|
| 关键点归一化 | 像素 / 1000.0 | `CANONICAL_PX=1000.0`，归一化坐标×1000 | ✅ |
| 关节顺序 | BODY_25 前 15 个 | `order: "BODY_25[:15]"` | ✅ |
| 躯干尺度锚点 | 躯干中位 0.218 | 采集时按 0.218 标定 | ✅（`194124` 实测 0.211）|
| 坐标区间 | [0.1, 0.5] 量级 | 同量级 | ✅ |

`kps` **已经插值到每个 CSI 时间戳**——也就是说**时间对齐这一步交接包已经完成了**，
适配器不需要再做帧级对齐。

---

## 四、怎么运行

### 4.1 数据转换（新增，我们这边）

```powershell
cd D:\WiFi-CSI\esp32-analysis

# 转换整个目录
python -u esp32_npz_adapter.py `
    --data-dir D:\WiFi-CSI\wiflow-esp32\data\cv `
    --out-dir D:\WiFi-CSI\wiflow-esp32\prep

# 按可见度过滤（腿部没拍到的帧不要）
python -u esp32_npz_adapter.py --data-dir ... --out-dir ... --min-visibility 0.4

# 自检（造假 npz 验证契约）
python -u esp32_npz_adapter.py --selftest
```

输出示例（真实数据）：
```
[死列] 跨 6 个文件统一检测: 18 维恒定
       其中落在真实 64 子载波内的死列 15 个: [0, 27, 29, 31, 33, 80, 107, ...]
       保留维度 = 3 x (64 - 5) = 177
[ok] cv_20261119_194124.npz   帧= 794 窗口=  39 维度= 177 死维= 18 可见度=0.39 躯干=0.211
[ok] cv_20261119_202041.npz   帧= 959 窗口=  47 维度= 177 死维= 18 可见度=0.75 躯干=0.103  [!]躯干标定偏差
...
  csi_windows.npy    (108, 177, 20)  float32
  all_keypoints.npy  (108, 15, 2)  float32
```

### 4.2 训练 + 评估

```powershell
cd D:\WiFi-CSI\wiflow-repro\repo

# 方式一：用现成的 train_esp32.py（管线→训练→评估一体）
python -u train_esp32.py --data-dir D:\WiFi-CSI\wiflow-esp32\prep `
    --out-dir D:\WiFi-CSI\wiflow-esp32\runs --finetune --epochs 60

# 方式二：用现成的 run.py（官方同款流程）
python -u run.py --data_dir D:\WiFi-CSI\wiflow-esp32\prep `
    --output_dir D:\WiFi-CSI\wiflow-esp32\runs --epochs 50 --finetune
```

> 两个入口都会**自动从 `csi_windows.npy` 推断输入维度**（177），并同时报均值姿态基线。

### 4.3 端到端验证

```powershell
cd D:\WiFi-CSI\wiflow-repro\repo
python -u verify_esp32_real.py
```

跑 5 组检查：官方 dataset 加载 → 标签逐样本核对 → CSI 窗口核对 → 降级模型前向 → 训练评估。

### 4.4 采集（需要硬件）

见 `host/docs/CV采集说明.md`。**最简单的方式是用一键脚本**：

```powershell
cd D:\WiFi-CSI\wiflow-esp32\host

# 自动探测串口 + 本机摄像头
powershell -ExecutionPolicy Bypass -File .\run_collect.ps1

# 显式指定串口
powershell -ExecutionPolicy Bypass -File .\run_collect.ps1 -Ports COM3 COM4 COM5

# 跨设备（手机当摄像头，需 https）
powershell -ExecutionPolicy Bypass -File .\run_collect.ps1 -Https
```

脚本会自动检查/安装 `pyserial`、检查端口占用、打印访问地址。**Ctrl-C 停止**。

等价的原始命令：

```powershell
python -I cv_collect.py --http                          # 本机摄像头
python -I cv_collect.py                                  # 跨设备 (https)
python -I cv_collect.py --ports COM3 COM4 COM5 --http    # 显式指定串口
python -I cv_collect.py --target-fps 30 --http           # 固定重采样帧率
```

浏览器打开 → 点「开启摄像头」→ 等标定完成 → 点「开始采集」。

**Windows 适配（我们已改，共 4 处）**：

| 问题 | 改动 |
|---|---|
| 串口探测写死 `/dev/ttyACM*`，Windows 必失败 | 新增 `detect_serial_ports()`，Windows 走 `COM*` |
| **蓝牙虚拟串口被误当板子** | COM3–COM6 都是蓝牙口（BTHENUM），能打开但永远没数据 → 会表现为"板子 ok 但帧率 0"，排查方向被带偏。已按 `hwid` 含 `BTHENUM` 排除 |
| 板子数量不足直接退出 | 改为**警告并继续启动** —— 界面本身有价值（看姿态推理/标定/可见度），且"板子少"与"板子坏"是两种故障，都要能开界面排查 |
| 缺 `pyserial` | 一键脚本自动安装 |

**其他注意**：
- 依赖：`numpy` + `pyserial`
- 烧录前先关掉 `cv_collect.py`（占用串口会导致 esptool 报错）
- 固件实际帧率约 **16–25 fps**（交接包 README 写的 65–75 fps 是三板合并后的估计值，实测 `meta.fps_native` 明显更低）
- MediaPipe CDN：jsdelivr 在部分网络下 TLS 握手失败，页面已改为**动态 import + 自动降级**（jsdelivr → unpkg → 本地 vendor），也可用 `?cdn=1` 强制切源

### 4.5 Demo 演示页（已跑通，可直接用）

```powershell
cd D:\WiFi-CSI\wiflow-esp32\demo\gui
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
# -> http://127.0.0.1:8000/
```

| 参数 | 说明 |
|---|---|
| `-Port 8080` | 换端口 |
| `-Bind 0.0.0.0` | 局域网可访问（手机也能看） |
| `?paused=1` | 启动时暂停 |
| `?baseline=1` | 叠加均值姿态基线（灰色虚线） |

**页面显示什么**：真值骨架（蓝）vs 模型预测（橙）逐帧对比 + 逐关键点误差条形图 +
滚动 PCK@20 / MPJPE + 「测试集整体」汇总表。

> **注意**：这个 demo 用的是**官方 540 维数据集 + 官方训练的模型**，
> 和 ESP32 采集的数据无关。它是用来理解 WiFlow 模型行为的参考，**不是 ESP32 链路的演示**。

**实测状态**：已生成 300 帧预览数据，浏览器实测通过 —— 蓝橙骨架正常叠加、
PCK@20 = 100.0%、MPJPE = 0.0049、无 JS 错误。

### 4.6 重新生成预览数据

```powershell
cd D:\WiFi-CSI\wiflow-esp32\demo\gui
python -u make_preview.py `
    --data-dir D:\WiFi-CSI\archive\preprocessed_csi_data `
    --checkpoint D:\WiFi-CSI\wiflow-repro\repo\best_pose_model_trained.pth `
    --out D:\WiFi-CSI\wiflow-esp32\demo\out --n 300
```
> 依赖官方 15GB 数据集。生成约需 1 分钟。

---

## 五、已采集数据的质量（实测）

| 文件 | 帧数 | 窗口 | 躯干 | 可见度 | 判定 |
|---|---|---|---|---|---|
| `193131` | 408 | 20 | 0.191 | 0.41 | ✗ **CSI 全是重复帧**（旧固件 bug） |
| `194124` | 794 | 39 | **0.211** ✓ | 0.39 | ✓ **唯一 CSI 有效 + 标定正确** |
| `194126` | 6 | — | — | — | ✗ 帧数不足 |
| `202041` | 959 | 47 | **0.103** ✗ | 0.75 | ⚠ CSI 有效但**标定用旧算法**（躯干差 2.1 倍）|
| `204738` | 18 | — | — | — | ✗ 帧数不足 |
| `205745` | 40 | 2 | 0.216 | 0.44 | ⚠ 仅 40 帧 |

**总窗口数 108**（stride=20，窗口不重叠）。这个量级**不足以训练**，只能做流程验证。

> `202041` 的躯干尺度是 0.103 而非官方的 0.218 —— 因为 PCK 用躯干归一化，
> **躯干尺度错了，PCK 就没有可比性**。要么重采，要么重新标定。

---

## 六、实测结果：第一个真实 ESP32 数字

用 `194124`（唯一有效的一份）跑通全链路后：

```
[real-esp32] 样本数 = 20
  模型     MPJPE=0.4011  PCK@10= 0.00%  PCK@20= 0.00%  PCK@30= 0.00%  PCK@50= 0.00%
  均值基线 MPJPE=0.0252  PCK@10=53.33%  PCK@20=83.33%  PCK@30=88.67%  PCK@50=97.00%
  PCK@20 相对基线: -83.33 个百分点
```

**这个数字必须这样解读**：

- PCK@20 = 0% **不是"模型完全不行"** —— 只训练了 2 个 epoch、只有 86 个训练样本、
  而且其中 2/3 的数据来自 `193131`（CSI 全是重复帧，等于噪声输入）。
- 真正说明问题的是：**均值基线 83.33%** 说明这批数据的姿态分布高度集中
  （一个人的一个动作段），模型只要输出平均姿态就能拿 83% —— 这正是
  **小数据集 + 单姿态分布下 PCK 会骗人**的典型案例。
- 结论：**这批数据只能证明流程通了，不能用来评价模型。**

### 与其他实验的关系

| 实验 | 数据 | PCK@20 | 基线 | 差值 |
|---|---|---|---|---|
| A 档（官方 540 维） | 官方 | 98.69% | 76.67% | **+22.02** |
| B 档（官方数据切 1 链路重训） | 官方 | 76.08% | 75.46% | **+0.63** |
| **C 档（真实 ESP32，本批次）** | 交接包 | 0.00% | 83.33% | **−83.33** |
| 曲昌乐的岭回归（240 维） | 交接包 | RMSE 0.125 vs 常数基线 0.095 | — | **−31.5%** |

**两条独立证据（B 档 + 曲昌乐的岭回归）指向同一结论：降级后模型学不出超出平均姿态的信息。**
C 档要补的是"频段 + 硬件 + 分布差异"这一项，需要合格的采集数据。

---

## 七、我们改了什么（与交接包的差异）

### 7.1 新增（我们这边）

| 文件 | 位置 | 说明 |
|---|---|---|
| `esp32_npz_adapter.py` | `esp32-analysis/` | npz → 官方同构 npy 适配器 |
| `verify_esp32_real.py` | `wiflow-repro/repo/` | 真实数据端到端验证 |
| `train_esp32.py` | `wiflow-repro/repo/` | C 档训练入口 |
| `utils/weight_init.py` | `wiflow-repro/repo/` | 按形状匹配复用官方权重 |
| `prep/` | 本目录 | 转换后的官方同构数据 |
| `demo/` | 本目录 | 模型行为演示页（含 Windows 启动脚本） |
| `demo/gui/run_demo.ps1` | 本目录 | ★ Windows 一键启动（替换 Linux 的 run_demo.sh） |

### 7.2 改了交接包的 3 个文件（各修了 1 个真实 bug）

| 文件 | 问题 | 改动 |
|---|---|---|
| `host/cv_collect.py` | ① 串口探测写死 `/dev/ttyACM*`，Windows 必失败<br>② 蓝牙虚拟串口（BTHENUM）被误当板子<br>③ 板子数不足直接退出，界面都打不开 | 加 `detect_serial_ports()`（Windows `COM*` + 排除 BTHENUM + 中文"蓝牙"描述）；板子数不足改为**警告并继续启动** |
| `host/cv_collect.html` | **静态 `import` MediaPipe** → jsdelivr 在本网络 TLS 握手失败时，**整个 ES module 不执行**，连 onclick 都绑不上 → 表现为「开启摄像头」按钮完全点不动 | 改**动态 `import()`** + 自动降级（jsdelivr → unpkg → 本地 vendor），加 `?cdn=<n>` 强制切源 |
| `demo/gui/make_preview.py` | **输出格式与 `server.py` 解析格式不匹配** —— 生成的是 `true_00..true_29, pred_00..pred_29`（分离），而 server 按上游 `save_all_predictions` 的**交错**格式解析，导致页面 `frames: 0` 全空 | 改成上游交错格式 `sample_id, true_kp0_x, true_kp0_y, pred_kp0_x, pred_kp0_y, ...`，坐标 ×1000 |

> `make_preview.py` 这个 bug 是**交接包里 demo 跑不起来的直接原因**（README 里说"已实测跑通"，
> 但那只测了生成阶段，没测 server 能否解析）。
>
> `cv_collect.html` 的静态 import 问题更隐蔽：按钮"点不动"时没有任何错误提示，
> 因为 script 根本没跑起来。**表现和"按钮被禁用"很像，但根因完全不同。**

### 7.3 新增的 Windows 启动脚本

| 文件 | 说明 |
|---|---|
| `host/run_collect.ps1` | 采集服务一键启动（自动装 pyserial、查端口占用、打印地址） |
| `demo/gui/run_demo.ps1` | Demo 页一键启动（替代 Linux 的 `run_demo.sh`） |

### 7.4 沿用（交接包原样）

`host/cv_collect.html` 的采集逻辑、`data/` **未做功能性改动**。原因：
- `cv_collect.py` 的采集设计是扎实的（三板独立线程、NTP 式时钟同步、标定冻结、可见度掩码），
  改动风险大于收益；
- 它的**已知数据问题**（`rssi` 全 0、`202041` 标定、tile 冗余、CSI 未归一化）
  全部可以在**适配层**解决，不必动采集端。

### 7.5 固件侧改动

| 文件 | 改动 |
|---|---|
| `firmware/idf-csi/main/main.c` | **广播地址改为运行时推导** —— 原代码硬编码 `192.168.5.255`（作者宿舍网段）。写错时**编译能过、板子能连、能出帧**，但自己发的 UDP 广播包发不出去 → CSI 帧率暴跌，看起来像"硬件坏了"。现在从 DHCP 拿到的 IP+掩码推导，**换路由器不用重编译** |
| `firmware/idf-csi/main/main.c` | **修 `WIFI_BW_HT20` → `WIFI_BW20`** —— 旧名只存在于 IDF v4.x，v5.5.6 编译直接失败（`did you mean 'WIFI_BW20'?`） |
| `firmware/idf-csi/main/main.c` | **修 `esp_ip4_addr_t` 结构变化** —— v5.x 里它是单个 `uint32_t` 不是 4 字节数组，原写法编译失败（`subscripted value is neither array nor pointer nor vector`）。改用 IDF 自己的写法 `htonl(info.ip.addr)` |
| `firmware/idf-csi/main/CMakeLists.txt` | **修 `-D` 凭据不转发** —— `idf.py -DWIFI_SSID=xxx` 设的是 CMake 变量，不会自动变成 C 宏，凭据根本进不了 `main.c`（板子连不上 WiFi，IP 0.0.0.0）。已加显式 `target_compile_definitions` 转发 |
| `firmware/idf-csi/sdkconfig.defaults` | **锁死 `CONFIG_IDF_TARGET="esp32s3"`** —— IDF 默认是 esp32，不锁的话编出来的 bin 刷到 S3 上毫无反应。另加 flash 参数对齐交接包 README 的 esptool 命令，并关掉用不到的蓝牙/OTA/secure boot |
| `firmware/WINDOWS_烧录指南.md` | 新增。Windows 编译烧录完整步骤（含 ESP-IDF 实际安装路径、GitHub 镜像方案、**编译慢的根因分析**） |
| `firmware/preflight_check.ps1` | 新增。烧录前环境自检（识别蓝牙串口、检查 ESP-IDF、核对广播地址方案） |
| `firmware/_api_check.py` | 新增。逐符号核对固件用到的 API 在各 ESP-IDF 版本是否存在 |
| `firmware/_build_test.ps1` | 新增。一键编译脚本，处理了所有环境坑（venv python、IDF_TARGET、关 ccache/configdep、`-j 4`） |
| `firmware/_compile_main.py` | 新增。单独编译 `main.c` 验证固件源码 + 凭据转发，不用等全量 1143 个目标 |

### 7.6 ESP-IDF 版本（交接包没写，是个缺口）

我把 v5.3.6 和 v5.5.6 的完整源码都下下来，逐符号核对固件用到的 **48 个符号**
（WiFi 核心 / 类型常量 / netif / 事件 / 日志 / NVS / UART / lwip / FreeRTOS）：

**两个版本全部存在 ✓** → 固件不挑版本。

建议用 **v5.5.6**（官方 `old: false` 的最新稳定版）。想跟同学环境完全一致就问他当时装的是哪个版本。

> ⚠️ 但"符号存在"不等于"能编译" —— 交接包固件里的 `WIFI_BW_HT20` 和
> `esp_ip4_addr_t` 两个用法在 v5.x 下是**编译错误**（不是找不到符号，是用法变了）。
> 详见 §7.5。

---

## 八、固件编译烧录（Windows）

完整步骤见 **[firmware/WINDOWS_烧录指南.md](file:///D:/WiFi-CSI/wiflow-esp32/firmware/WINDOWS_烧录指南.md)**。

**当前状态**：ESP-IDF v5.5.6 已装在 `D:\WiFi-CSI\application\v5.5.6\esp-idf`，
固件**已完整编译通过**，三个烧录产物都验证过了：

```
build/csi_check.bin                       781.9 KB   → 0x10000
build/bootloader/bootloader.bin            20.2 KB   → 0x0
build/partition_table/partition-table.bin   3.0 KB   → 0x8000
```

验证：目标架构 `Tensilica Xtensa`（esp32s3）✓；`strings csi_check.bin` 能读到凭据 ✓；
`main.c` 单独编译 PASS，凭据宏 `-DWIFI_SSID="..."` 正确进入命令 ✓。

> ⚠️ 现在的 bin 里是**占位凭据**（TestAP/testpass123），不能直接烧。
> 拿到真实 SSID/密码后重编一次（增量编译，很快）。

### ⚠️ 编译在本机很慢 —— 原因已定位

**微软电脑管家**（`MSPCManagerService`，系统预装的商店应用 `Microsoft.MicrosoftPCManager_3.17.11.0`，
不是你装的）会对 gcc 生成的每个中间文件做实时扫描。严格归因（编译 86.3 秒测所有进程 CPU 增量）：

```
MSPCManagerService   252.8 s   ← 占满近 3 个核
所有 gcc / cc1       CPU ≈ 0   ← 全在等它放行
```

**它对并发极其敏感 —— 并发越低反而越快**：

| 并发 | 每文件 | 管家 CPU 增量 |
|---|---|---|
| **1** | **1.7 s** | **1.4 s** ← 管家几乎不干预 |
| 2 | 1.1 s | 3.3 s |
| 8 | 10.8 s | 252.8 s ← 雪崩 |

另外还有两个独立问题也已解决：**ccache 挂死**（默认缓存目录不可写）和
**`esp-idf-configdep` 并发退化**（它要并发读写 ninja 的 `.ninja_deps`）。

### 👉 想彻底解决（可选，需要你手动做）

**「微软电脑管家」→ 防护设置 → 排除项 → 添加文件夹**：

```
D:\WiFi-CSI
C:\Users\25001\.espressif
```

加完后全量编译约 10 分钟，不用等 1～2 小时。

> 火绒实测 CPU 增量为 0，不是瓶颈；Windows Defender 实时保护本来就是关的。

**不改系统设置的替代方案**（当前采用）：

```powershell
cd D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi\build
ninja -j 2 all
```

> ⚠️ 编译期间**不要**跑别的命令（尤其别用 `Get-ChildItem -Recurse` 扫 build 目录），
> 实测能把单文件从 1.7 秒拖到 120 秒以上。
> ⚠️ 也**不要**同时跑第二个 ninja —— 两个实例抢同一个 build 目录会互相拖死。

### 速查

```powershell
# 0) 烧录前自检（会告诉你还缺什么）
cd D:\WiFi-CSI\wiflow-esp32\firmware
powershell -ExecutionPolicy Bypass -File .\preflight_check.ps1

# 1) 编译（用一键脚本，它处理了所有环境坑）
cd D:\WiFi-CSI\wiflow-esp32\firmware
powershell -ExecutionPolicy Bypass -File .\_build_test.ps1
#    拿到真凭据后改脚本里的 $idfArgs 两行

# 2) 烧录 3 块板（app 在 0x10000，idf.py flash 会自动处理）
idf.py -p COM7 flash
idf.py -p COM8 flash
idf.py -p COM9 flash

# 3) 验证出的是真数据
cd D:\WiFi-CSI\wiflow-esp32\host
powershell -ExecutionPolicy Bypass -File .\run_collect.ps1 -Ports COM7 COM8 COM9
```

**五个最容易踩的坑**：
1. **目标芯片默认是 esp32 不是 esp32s3** → 编出来的 bin 刷到 S3 上毫无反应（已修，见 `sdkconfig.defaults`）
2. **固件用了 IDF v4.x 的两个旧 API** → `WIFI_BW_HT20` 和 `esp_ip4_addr_t` 结构，v5.5.6 编译直接失败（已修）
3. **`main/CMakeLists.txt` 没转发 `-D`** → 凭据进不了 C 宏，板子连不上 WiFi（已修）
4. **ccache 缓存目录不可写** → ccache 挂死，编译在跑但零产出（已修：关掉 ccache）
5. **采集服务占着串口时烧录** → esptool 报 `multiple access on port`，误以为板子坏了

---

## 九、交接包里我们**没有采用**的部分

| 部分 | 原因 |
|---|---|
| `03-模型/code/esp32_pose_model.py` | 强制 `num_inputs % 20 == 0`、TCN 通道 `[240,200,240]`、参数量仅 547,382。我们的 `WiFlowPoseModel(num_inputs, num_channels)` 更通用，且**同一 240 维下参数量 1,384,742**（2.5 倍） |
| `03-模型/code/train_esp32.py` | 标签是 `torch.zeros(N_KP, 2)` 占位，PCK 恒为 0；我们改走官方 `all_keypoints.npy` 契约 |
| `03-模型/code/models/` | 交接包从上游拷贝的组件副本，我们的 `wiflow-repro/repo/models/` 已有（且已修 `groups=20` 硬编码） |
| `04-demo页面/` | 已整合进 `demo/`，但它用的是官方 540 维数据，与 ESP32 链路无关 |

---

## 十、已知问题与坑（继承自交接包 + 我们新发现的）

### 硬件层

| 坑 | 状态 | 处理 |
|---|---|---|
| Arduino 版 `csi_mesh` 发重复占位数据 | ✗ **禁止使用** | 必须用 `idf-csi` |
| 固件 `put_int()` 只支持 0-999，超过后序号错位 | ✅ 已修（源码里） | 若拿到旧固件要重新编译 |
| 烧录地址：app 在 `0x10000` 不是 `0x0` | ⚠ 易错 | 只烧 app 到 `0x0` 会覆盖 bootloader，板子卡在 SHA-256 失败重启循环 |
| `main.c` 广播地址硬编码 `192.168.5.255` | ⚠ 需改 | 改成你所在网段的广播地址 |
| WPA2/WPA3 混合模式连不上 | ⚠ | 必须纯 WPA2-PSK；手机热点有 AP 隔离导致 peers=0 |
| 波特率必须 `--baud 921600` | ⚠ | 默认 115200 会让帧率掉到个位数 |
| 采集服务占串口时 esptool 报错 | ⚠ | 烧录前先关掉 `cv_collect.py` |

### 数据层（我们新发现）

| 问题 | 影响 | 处理 |
|---|---|---|
| CSI 未归一化（原始幅度） | 直接喂模型，BatchNorm 统计量对不上 | ✅ 适配器已修 |
| 39/240 维死列 | BatchNorm 除零 → NaN | ✅ 适配器已修（跨文件统一） |
| tile 冗余 16/80 维 | 无信息 + 破坏相关结构 | ✅ 适配器已去掉 |
| `202041` 躯干标定 0.103 | PCK 不可比 | ⚠ **需重采或重标定** |
| `rssi` 字段全 0（老数据） | 无法判断链路强弱 | ✅ 新采数据已修复 |
| 6 个 npz 全部不能直接训练 | 样本量不足 | ⚠ **需正式采集** |

---

## 十一、接下来的安排

### 11.1 依赖同学的（关键路径）

| # | 事项 | 为什么急 |
|---|---|---|
| 1 | **正式采集一批合格数据** | 现在 108 个窗口，连训练都不够。目标：**≥10 段**，每段 1-2 分钟 |
| 2 | **开阔场地重采** | 现有数据全在宿舍采的（路由器与板子之间隔着柜子，RSSI -67~-75 dBm 偏低）。搬到无遮挡场地重采，用同一脚本对比运动能量比值 **和 RSSI** |
| 3 | **修 `202041` 的标定** | 或直接重采 |
| 4 | 确认 `idf-csi` 固件能在我这边编译烧录 | 硬件交接 |

### 11.2 我们这边（不依赖任何人，可立刻做）

| # | 事项 | 状态 |
|---|---|---|
| 1 | npz → 官方同构适配器 | ✅ 完成，自检通过 |
| 2 | C 档训练入口（`train_esp32.py`） | ✅ 完成，端到端验证通过 |
| 3 | 真实数据端到端验证 | ✅ 完成，拿到第一个真实数字 |
| 4 | 统一死列集合的跨文件检测 | ✅ 完成 |
| 5 | 可见度掩码接入 loss | 🔄 待做（`vis` 已在适配器里保留，训练时按帧过滤）|
| 6 | 相位校准（STO 补偿） | ⏳ 未开始 —— 交接包 README 认为这是性价比最高的改进方向 |
| 7 | 动作分类（复用 `kps` 自动打标签） | ⏳ 未开始 —— 交接包 README 建议先做这个 |

### 11.3 需要跟同学确认的

1. `202041` 的标定 bug 何时修 / 是否重采？
2. 能否补一批**开阔场地**的数据（这是判断"环境是不是瓶颈"的唯一办法）？
3. 四块 ESP32-S3 何时能交接？需要我这边能烧板子、验固件（排除假 CSI）
4. `cv_collect.py` 在 Windows 上的串口号（`COM3`/`COM4`/`COM5`）与固件广播地址
5. 三板的时间对齐精度实测值（README 说 <25 ms，但只有两个文件有 `clock_offset` 记录）

---

## 十二、文件索引

| 内容 | 路径 |
|---|---|
| **本说明** | `wiflow-esp32/README.md` |
| **Windows 烧录指南** | `wiflow-esp32/firmware/WINDOWS_烧录指南.md` |
| **板子如何连上路由器** | `wiflow-esp32/firmware/板子如何连上路由器.md` |
| **烧录前自检脚本** | `wiflow-esp32/firmware/preflight_check.ps1` |
| 采集一键启动 | `wiflow-esp32/host/run_collect.ps1` |
| Demo 一键启动 | `wiflow-esp32/demo/gui/run_demo.ps1` |
| npz 适配器 | `esp32-analysis/esp32_npz_adapter.py` |
| CSV 管线（另一条路线） | `esp32-analysis/esp32_pipeline.py` |
| 可行性验证（运动能量比） | `esp32-analysis/esp32_feasibility.py` |
| C 档训练入口 | `wiflow-repro/repo/train_esp32.py` |
| 端到端验证（真实数据） | `wiflow-repro/repo/verify_esp32_real.py` |
| 端到端验证（假数据） | `wiflow-repro/repo/verify_esp32_entry.py` |
| 采集说明（交接包原文） | `wiflow-esp32/host/docs/CV采集说明.md` |
| 交接包原文（保留） | `D:\WiFi-CSI\wiflow交接包\wiflow\README.md` |
| 官方同构数据 | `wiflow-esp32/prep/` |
