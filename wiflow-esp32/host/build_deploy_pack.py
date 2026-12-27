"""打包实时动作识别部署包 —— 给硬件所在机器用

产出目录 (默认 D:/WiFi-CSI/deploy_action):
    model/
        best_action.pth      模型权重 (含清洗掩码、动作清单、训练配置)
        models/              模型代码 (adapter_model.py / pose_model.py / tcn.py / ...)
        semantic_features.py 语义量定义 (推理要用)
    host/
        action_server.py     实时推理服务 (串口 -> CSI -> 动作 -> HTTP/WebSocket)
        deploy_check.py      部署自检
    requirements.txt
    README.md

用法:
    python build_deploy_pack.py --ckpt D:/WiFi-CSI/wiflow-esp32/runs_action/best_action.pth
"""
import os
import sys
import json
import shutil
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "wiflow-repro", "repo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\WiFi-CSI\wiflow-esp32\runs_action\best_action.pth")
    ap.add_argument("--out", default=r"D:\WiFi-CSI\deploy_action")
    ap.add_argument("--prep-dir", default=r"D:\WiFi-CSI\wiflow-esp32\prep_action")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        sys.exit("权重不存在: %s" % args.ckpt)

    os.makedirs(args.out, exist_ok=True)
    for sub in ["model/models", "host"]:
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    # ---- 1. 权重 + 元数据 ----
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    margs = blob.get("args", {})

    # 把清洗掩码写进 checkpoint —— 部署时必须用同一套掩码
    meta_path = os.path.join(args.prep_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            pmeta = json.load(f)
        blob["clean_meta"] = {
            "dead_columns": pmeta["dead_columns"],
            "feature_dim": pmeta["feature_dim"],
            "dim_mode": pmeta["dim_mode"],
            "action_names": pmeta["action_names"],
            "action_cn": pmeta["action_cn"],
        }
        # 显式存一份活列索引, 部署时直接用
        dead = set(pmeta["dead_columns"])
        live = [b * 80 + i for b in range(3) for i in range(64)
                if (b * 64 + i) not in dead]
        blob["live_index"] = np.asarray(live, dtype=np.int64)
        print("已写入清洗元数据: %d 个死列, %d 维活列"
              % (len(pmeta["dead_columns"]), len(live)))

    out_ckpt = os.path.join(args.out, "model", "best_action.pth")
    torch.save(blob, out_ckpt)
    print("权重: %s (%.1f MB)" % (out_ckpt, os.path.getsize(out_ckpt) / 1e6))

    # ---- 2. 模型代码 ----
    for fn in ["adapter_model.py", "pose_model.py", "tcn.py", "convnet.py", "attention.py", "__init__.py"]:
        src = os.path.join(REPO, "models", fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, "model", "models", fn))
    shutil.copy2(os.path.join(REPO, "semantic_features.py"),
                 os.path.join(args.out, "model", "semantic_features.py"))
    print("模型代码已拷贝")

    # ---- 3. 部署脚本 ----
    shutil.copy2(os.path.join(HERE, "deploy_check.py"),
                 os.path.join(args.out, "host", "deploy_check.py"))
    print("部署脚本已拷贝")

    # ---- 4. requirements ----
    with open(os.path.join(args.out, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write("# ESP32 动作识别实时推理依赖\n")
        f.write("torch>=2.0\n")
        f.write("numpy>=1.21\n")
        f.write("pyserial>=3.5\n")
        f.write("flask>=2.2\n")
    print("requirements.txt 已写入")

    # ---- 5. README ----
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(_readme(blob, margs))
    print("README.md 已写入")

    print("\n部署包完成: %s" % args.out)
    print("  把整个目录拷到目标机器, 然后:")
    print("    pip install -r requirements.txt")
    print("    python host/deploy_check.py --ckpt model/best_action.pth --check-serial")
    return 0


def _readme(blob, margs):
    cm = blob.get("clean_meta", {})
    r = blob.get("result", {})
    names = cm.get("action_names", [])
    cn = cm.get("action_cn", {})
    lines = []
    lines.append("# ESP32 实时动作识别 —— 部署包\n")
    lines.append("## 这个包做什么\n")
    lines.append("```")
    lines.append("3 块 ESP32 -> 串口 -> CSI (240 维) -> 滑窗 -> 降级适配模型 -> 动作类别")
    lines.append("```\n")
    lines.append("输出格式:\n")
    lines.append("```json")
    lines.append('{"action": "left_hand_raise", "action_cn": "左侧抬", "confidence": 0.87,')
    lines.append(' "raw_scores": {...}, "pose": [[x,y], ... 15 点]}')
    lines.append("```\n")
    lines.append("## 快速开始\n")
    lines.append("```powershell")
    lines.append("pip install -r requirements.txt")
    lines.append("")
    lines.append("# 1. 先自检 (环境 / 权重 / 推理速度 / 串口)")
    lines.append("python host/deploy_check.py --ckpt model/best_action.pth --check-serial")
    lines.append("")
    lines.append("# 2. 启动实时服务")
    lines.append("python host/action_server.py --ckpt model/best_action.pth --ports COM3 COM4 COM5")
    lines.append("```\n")
    lines.append("## 训练配置\n")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 输入维度 | %s 维 |" % cm.get("feature_dim", margs.get("dim", "?")))
    lines.append("| 窗口 | %s 帧 |" % margs.get("window", "?"))
    lines.append("| 回归目标 | %s |" % margs.get("target_mode", "?"))
    lines.append("| 动作类别 | %d 类 |" % len(names))
    lines.append("| 训练结果 | 动作准确率 %.4f |" % r.get("cls_acc", 0))
    lines.append("")
    if names:
        lines.append("### 动作类别清单\n")
        lines.append("| id | 名称 | 中文 |")
        lines.append("|---|---|---|")
        for i, n in enumerate(names):
            lines.append("| %d | `%s` | %s |" % (i, n, cn.get(n, "")))
        lines.append("")
    lines.append("## 重要: 清洗掩码必须一致\n")
    lines.append("模型权重里存了 `live_index`（活列索引）和 `clean_meta.dead_columns`（死列）。")
    lines.append("**推理时必须用同一套掩码**——换了掩码就等于换了输入维度，模型直接失效。\n")
    lines.append("```python")
    lines.append("blob = torch.load('model/best_action.pth', weights_only=False)")
    lines.append("live = blob['live_index']          # 直接用, 不要自己重算")
    lines.append("x = csi_240[:, live]                # (T, 156)")
    lines.append("```\n")
    lines.append("死列是 ESP32 硬件固有的 DC/guard 子载波（每板索引 0 和 27~37），")
    lines.append("**板子不变就不会变**，所以掩码是固定的。\n")
    lines.append("## 现场部署注意\n")
    lines.append("1. **板子位置要和训练时一致**——这是准确率的最大影响因素，不是模型问题。")
    lines.append("2. **窗口要够长**——诊断显示 10 秒窗口比 1 秒窗口准确率高 70%。")
    lines.append("3. **每块板都要读到**——串口读不到会静默产生全 0 帧（历史踩过的坑）。")
    lines.append("4. **实时性**：单窗口 forward < 20ms，采集帧率 ~15fps，窗口 20~75 帧，")
    lines.append("   每次推理有 1.3~5 秒余量，CPU 完全够。\n")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
