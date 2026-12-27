"""单独编译 main.c, 验证固件源码本身能编过。

为什么需要这个:
ESP-IDF 全量构建有 1145 个目标, 在当前环境里每个 gcc 进程启动要 8-69 秒
(沙箱的进程创建开销), 全量跑完要几个小时。而真正需要立刻确认的只有
两件事:
  1) main.c 本身语法/类型/头文件都正确
  2) 凭据真的变成了 C 宏进了编译命令 (-DWIFI_SSID / -DWIFI_PASS)

这两件事看 compile_commands.json + 单独编译 main.c 就能验证, 不用等全量。

用法:
  python _compile_main.py
"""
import json
import os
import shlex
import subprocess
import sys
import time

FW = r"D:\WiFi-CSI\wiflow-esp32\firmware\idf-csi"
BUILD = os.path.join(FW, "build")
CC = os.path.join(BUILD, "compile_commands.json")


def find_main_entry():
    with open(CC, "r", encoding="utf-8") as f:
        entries = json.load(f)
    for e in entries:
        if "wiflow-esp32" in e["file"] and e["file"].endswith("main.c"):
            return e
    return None


def split_windows(cmd):
    """切分 compile_commands.json 里的 command (Windows 命令行格式)。

    两个坑:
    1. 里面有 `@"path/to/flags.rsp"` 这种形式, PowerShell 会把 @" 当 here-string
       开头而报错, 所以不能直接 Invoke-Expression。
    2. 更要命的是转义引号: build.ninja 里的 DEFINES 形如
       `-DWIFI_SSID=\"TestAP\"`。反斜杠是 **Windows 命令行/JSON 的转义标记**,
       真正传给 gcc 的是 `-DWIFI_SSID="TestAP"` -- 引号必须保留(它把宏值
       包成 C 字符串字面量)。如果把反斜杠和引号一起剥掉, gcc 收到的就是
       `-DWIFI_SSID=TestAP`, 宏展开成裸标识符 TestAP ->
       编译报 "'TestAP' undeclared"。反过来把裸引号也留着又会报
       "stray '\\' in program"。

    所以这里: 反斜杠+引号 -> 只保留引号; 裸引号 -> 也只保留引号
    (它是宏值的一部分, 不是分组符)。其他位置的裸引号是分组符, 剥掉。
    """
    out = []
    cur = []
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\" and i + 1 < n and cmd[i + 1] == '"':
            # 转义引号 -> 保留引号本身, 去掉反斜杠
            cur.append('"')
            i += 2
            continue
        if ch == '"':
            # 裸引号: 在 -D 宏值里它是字符串字面量的定界符, 必须保留;
            # 在别处(如 @"rsp 文件路径")它只是分组符, 也保留无害,
            # 因为 gcc 收到带引号的路径同样能打开。
            cur.append('"')
            i += 1
            continue
        if ch == " ":
            if cur:
                out.append("".join(cur))
                cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    if cur:
        out.append("".join(cur))
    return out


def main():
    entry = find_main_entry()
    if entry is None:
        print("FAIL: compile_commands.json 里找不到 main.c")
        return 1

    cmd = entry["command"]
    args = split_windows(cmd)

    # 确认凭据宏在里面
    has_ssid = any(a.startswith("-DWIFI_SSID=") for a in args)
    has_pass = any(a.startswith("-DWIFI_PASS=") for a in args)
    ssid = next((a for a in args if a.startswith("-DWIFI_SSID=")), None)
    passw = next((a for a in args if a.startswith("-DWIFI_PASS=")), None)
    print("=" * 60)
    print("凭据宏检查:")
    print(f"  WIFI_SSID 宏: {'有' if has_ssid else '没有!!'}  {ssid}")
    print(f"  WIFI_PASS 宏: {'有' if has_pass else '没有!!'}  {passw}")

    # 目标芯片检查: 从 gcc 可执行文件名就能看出来
    gcc = next((a for a in args if "xtensa-esp" in a.lower() and a.lower().endswith(".exe")), None)
    print(f"  编译器: {gcc}")
    if gcc and "esp32s3" not in gcc.lower():
        print("  !! 目标芯片不是 esp32s3")
    elif gcc:
        print("  目标芯片: esp32s3  OK")

    # 换输出文件, 避免动到 ninja 的产物
    out_obj = os.path.join(BUILD, "probe_main.obj")
    new_args = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "-o":
            skip = True
            continue
        if a == "-MD":
            continue
        if a == "-MF":
            skip = True
            continue
        if a == "-MT":
            skip = True
            continue
        # gcc 的 @file 语法要求路径不带引号: @"C:/x/cflags" 会被当成
        # 字面文件名(带引号)从而找不到, 表现为一堆 _REENT undeclared
        # 之类的头文件内部报错, 极具误导性。
        if a.startswith('@"') and a.endswith('"'):
            a = "@" + a[2:-1]
        new_args.append(a)
    new_args += ["-MD", "-MT", "probe_main.obj", "-MF", "probe_main.obj.d", "-o", out_obj]

    # 工作目录必须是 build/, 因为 rsp 里全是相对路径
    print("=" * 60)
    print(f"编译 main.c ... (cwd={BUILD})")
    t0 = time.time()
    proc = subprocess.run(new_args, cwd=BUILD, capture_output=True, text=True)
    dt = time.time() - t0

    print(f"退出码: {proc.returncode}   耗时: {dt:.1f}s")
    if proc.stdout.strip():
        print("--- stdout ---")
        print(proc.stdout[-4000:])
    if proc.stderr.strip():
        print("--- stderr ---")
        print(proc.stderr[-4000:])

    ok = proc.returncode == 0 and os.path.exists(out_obj)
    print("=" * 60)
    print(f"结果: {'PASS  main.c 编译通过' if ok else 'FAIL'}")
    if ok:
        print(f"产物: {out_obj}  ({os.path.getsize(out_obj)} bytes)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
