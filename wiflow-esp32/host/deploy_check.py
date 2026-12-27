"""部署可行性自检 —— 回答"同学那台 Windows 机器能不能跑这个模型"

检查项
------
1. Python + PyTorch 环境
2. 模型权重能否加载 + forward 能否跑
3. 单窗口推理耗时 (决定实时性)
4. 内存占用
5. 串口能否打开 (板子是否插好)

用法:
    python deploy_check.py --ckpt D:/WiFi-CSI/wiflow-esp32/runs_action/best_action.pth
    python deploy_check.py --ckpt ... --check-serial
"""
import os
import sys
import time
import json
import argparse
import platform

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="部署可行性自检")
    ap.add_argument("--ckpt", default=r"D:\WiFi-CSI\wiflow-esp32\runs_action\best_action.pth")
    ap.add_argument("--check-serial", action="store_true")
    ap.add_argument("--ports", type=int, default=3)
    args = ap.parse_args()

    print("=" * 62)
    print("ESP32 动作识别模型 部署自检")
    print("=" * 62)

    # ---- 1. 环境 ----
    print("\n[1] 运行环境")
    print("  Python  %s" % sys.version.split()[0])
    print("  平台    %s / %s" % (platform.system(), platform.machine()))
    try:
        import torch
        print("  PyTorch %s  (CUDA %s)" % (torch.__version__, torch.cuda.is_available()))
    except ImportError:
        print("  [FAIL] 没装 PyTorch: pip install torch")
        return 1

    try:
        import numpy
        print("  NumPy  %s" % numpy.__version__)
    except ImportError:
        print("  [FAIL] 没装 NumPy")
        return 1

    try:
        import serial
        print("  pyserial %s" % serial.__version__)
    except ImportError:
        print("  [warn] 没装 pyserial (pip install pyserial) —— 只影响采集, 不影响推理")

    # ---- 2. 加载模型 ----
    print("\n[2] 模型权重")
    if not os.path.exists(args.ckpt):
        print("  [FAIL] 权重不存在: %s" % args.ckpt)
        return 1
    print("  文件: %s  (%.1f MB)" % (os.path.basename(args.ckpt),
                                    os.path.getsize(args.ckpt) / 1e6))
    try:
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        margs = blob.get("args", {})
        print("  训练时配置: 目标=%s 特征=%s 窗口=%d 维=%d"
              % (margs.get("target_mode", "?"), margs.get("feature", "?"),
                 margs.get("window", 20), margs.get("dim", 156)))
        if "result" in blob:
            r = blob["result"]
            print("  训练结果: 动作准确率 %.4f  回归/基线 %.4f"
                  % (r.get("cls_acc", 0), r.get("reg_vs_baseline", 0)))
    except Exception as e:
        print("  [FAIL] 加载失败: %s" % e)
        return 1

    # 模型代码可能在同级的 models/ (仓库布局), 也可能在 ../model/models/ (部署包布局)
    for cand in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                              "wiflow-repro", "repo"),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]:
        cand = os.path.abspath(cand)
        if os.path.isdir(os.path.join(cand, "models")):
            sys.path.insert(0, cand)
            break
    try:
        from models.adapter_model import AdapterPoseModel
    except Exception as e:
        print("  [FAIL] 导入模型代码失败: %s" % e)
        print("         需要 models/ 目录和权重放在一起 (部署包里是 ../model/models/)")
        return 1

    in_dim = margs.get("dim", 156)
    target_mode = margs.get("target_mode", "pose")
    cm = blob.get("clean_meta", {})
    if cm.get("feature_dim"):
        in_dim = int(cm["feature_dim"])
    n_actions = len(cm.get("action_names", [])) or 13
    n_sem = 11 if target_mode == "semantic" else 10
    model = AdapterPoseModel(in_dim=in_dim, n_actions=n_actions,
                             target_mode=target_mode, n_semantic=n_sem)
    try:
        model.load_state_dict(blob["model"])
        print("  [OK] 权重加载成功, 参数 %d"
              % sum(p.numel() for p in model.parameters()))
    except Exception as e:
        print("  [FAIL] 权重不匹配: %s" % e)
        return 1

    # ---- 3. forward 与耗时 ----
    print("\n[3] 推理性能")
    model.eval()
    x = torch.randn(1, in_dim, 20)
    with torch.no_grad():
        t0 = time.time()
        for _ in range(5):
            out = model(x)
        dt = (time.time() - t0) / 5
    print("  单窗口 forward: %.1f ms" % (dt * 1000))
    reg = out[0] if isinstance(out, tuple) else out
    print("  输出形状: %s" % (tuple(reg.shape),))
    if isinstance(out, tuple) and len(out) > 1:
        print("  分类 logits: %s" % (tuple(out[1].shape),))
    fps = 1.0 / dt if dt > 0 else 0
    print("  理论上限: %.0f 次/秒 (实际受串口采集帧率限制)" % fps)
    print("  采集帧率 ~15fps, 窗口 20-75 帧 -> 每次推理有 %.1f~%.1f 秒可算"
          % (20 / 15, 75 / 15))

    # ---- 4. 内存 ----
    print("\n[4] 资源占用")
    try:
        import psutil
        proc = psutil.Process()
        print("  当前进程内存: %.0f MB" % (proc.memory_info().rss / 1e6))
    except ImportError:
        print("  (装 psutil 可看内存: pip install psutil)")

    # ---- 5. 串口 ----
    if args.check_serial:
        print("\n[5] 串口检查")
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()
                     if p.vid is not None and p.pid is not None
                     and (p.vid, p.pid) in [(0x303A, 0x1001), (0x303A, 0x0002)]]
            if not ports:
                ports = [p.device for p in list_ports.comports() if "COM" in p.device]
            print("  找到 %d 个候选串口: %s" % (len(ports), ports))
            if len(ports) < args.ports:
                print("  [warn] 期望 %d 块板, 只找到 %d 个" % (args.ports, len(ports)))
        except ImportError:
            print("  [skip] 没装 pyserial")
        try:
            from serial.tools import list_ports
            for p in list_ports.comports():
                if "Bluetooth" in (p.description or "") or "BTHENUM" in str(p.device):
                    continue
                print("    %s  %s" % (p.device, p.description))
        except Exception:
            pass

    print("\n" + "=" * 62)
    print("自检完成。上面 [FAIL] 的项必须解决, [warn] 的项按需处理。")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
