"""读串口判断板子上现有固件能不能直接用（不烧录也能诊断）。

为什么需要这个
--------------
交接包里的固件有几个坑，其中两个是**静默失败**：
  1. `put_int()` 只支持 0-999 三位数，序号是 uint32 无限增长的，超过 999 后
     数字错位（`123,64,-66` -> `G82,64,-66`）。主机解析器会丢弃这些行，
     表现是"跑一段时间后帧率崩掉、数据全丢"。
  2. Arduino 版固件发的根本不是真 CSI，是重复的等差占位数据
     （`1, 3.61, 6.4, 9.22...`），运动能量恒为 0。

采集脚本 `cv_collect.py` 故意**不校验 seq**（它只用来排序，而时间戳是按
到达时刻打的），所以这两种坏数据在界面上都只表现为"帧率低"，
看不出原因。这个脚本把原因区分出来。

用法
----
    python check_firmware.py                 # 自动探测所有板
    python check_firmware.py COM7 COM8       # 指定端口

判定结果
--------
    OK        固件正常，可以直接用，不用烧录
    OLD_PUT_INT  旧版 put_int bug，序号超 999 后开始丢帧 -> 必须重编译重刷
    FAKE_CSI     发的是占位数据（Arduino 版）-> 必须刷 ESP-IDF 版
    BAD_WIDTH    字段数不对 -> 固件格式不对
    NO_DATA      串口能打开但没有数据 -> 可能是波特率/接线/没连上 WiFi
    NO_PORT      没找到 ESP32 串口
"""

import argparse
import collections
import math
import re
import sys
import time

BAUD = 921600          # 固件和采集脚本都用这个
EXPECT_NSUB = 64      # ESP32-S3 HT20 的 LLTF 子载波数
EXPECT_FIELDS = 3 + 2 * EXPECT_NSUB   # seq,nsub,rssi + 64 组 re/im = 131
SEQ_RE = re.compile(r"^\d+$")

# 一行应该是: seq,nsub,rssi,re0,im0,re1,im1,...  共 131 个字段
FIELD_COUNT = EXPECT_FIELDS


def detect_ports():
    """自动探测 ESP32 串口。

    蓝牙虚拟串口(BTHENUM)能打开但永远没数据，必须排除 —— 否则会误判成
    "板子坏了"。判据用硬件 ID，不靠中文描述（英文系统上描述不可靠）。
    """
    found = []
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            hwid = (p.hwid or "").upper()
            desc = (p.description or "").upper()
            if "BTHENUM" in hwid or "蓝牙" in desc:
                continue
            if p.vid is not None and p.pid is not None:
                found.append(p.device)
    except Exception as e:
        print(f"[!] 串口枚举失败: {e}")
    return sorted(found)


def classify(lines):
    """把读到的原始行分类，返回 (判定, 依据列表)。"""
    evidence = []

    good = 0        # 格式正确的真帧
    bad_seq = 0     # 序号解析不了（put_int 溢出）
    fake = 0        # 占位数据特征
    bad_width = 0
    other = 0

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if len(p) != FIELD_COUNT:
            bad_width += 1
            continue
        # 序号必须是纯数字 —— 老 put_int 会写出 "G82" 这种
        if not SEQ_RE.match(p[0].strip()):
            bad_seq += 1
            continue
        # 占位数据特征：幅度序列是等差数列
        #
        # 实测对照（用交接包那两个 npz 反生成 CSV 验的）：
        #   作废的 193131: 幅度 1, 3.606, 6.403, 9.22, 12.042, ...
        #                  差分 2.606, 2.798, 2.816, 2.822, 2.824, ...（近似恒定 ~2.8）
        #                  差分离散度 = 0.368
        #   有效的 194124: 幅度 0, 17.263, 18.111, 17.117, 16.125, ...
        #                  差分 17.263, 0.848, -0.994, -0.993, -0.6, ...（乱跳）
        #                  差分离散度 = 2.857 ~ 5.385
        # 两者分得很开（0.37 vs 4.07），阈值取 1.0。
        #
        # 注意要在**幅度**上判断 —— 固件输出 re,im 交替，采集端也是先算
        # 幅度 √(re²+im²) 再分析。
        try:
            re_vals = [float(x) for x in p[3::2]]
            im_vals = [float(x) for x in p[4::2]]
        except ValueError:
            other += 1
            continue
        head = [math.sqrt(re_vals[i] ** 2 + im_vals[i] ** 2) for i in range(min(8, len(re_vals)))]
        diffs = [head[i + 1] - head[i] for i in range(len(head) - 1)]
        nonzero = [d for d in diffs if abs(d) > 1e-9]
        if nonzero:
            spread = (max(nonzero) - min(nonzero)) / (sum(abs(d) for d in nonzero) / len(nonzero))
            if spread < 1.0:
                fake += 1
                continue
        good += 1

    total = good + bad_seq + fake + bad_width + other
    evidence.append(f"总行数 {total}：合法真帧 {good} / 序号错位 {bad_seq} / "
                    f"占位特征 {fake} / 宽度不对 {bad_width} / 其他 {other}")

    if total == 0:
        return "NO_DATA", evidence
    if bad_seq > good * 0.2 and bad_seq > 5:
        return "OLD_PUT_INT", evidence
    if fake > good:
        return "FAKE_CSI", evidence
    if bad_width > good:
        return "BAD_WIDTH", evidence
    if good > 0:
        return "OK", evidence
    return "NO_DATA", evidence


def read_port(port, seconds):
    """读串口若干秒，返回原始行列表。"""
    import serial
    lines = []
    try:
        ser = serial.Serial(port, BAUD, timeout=0.2)
    except Exception as e:
        return None, f"打不开串口: {type(e).__name__}: {e}"
    try:
        t_end = time.time() + seconds
        buf = b""
        while time.time() < t_end:
            try:
                chunk = ser.read(4096)
            except Exception as e:
                return lines, f"读取中断: {type(e).__name__}: {e}"
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                lines.append(line.decode("utf-8", "ignore"))
    finally:
        try:
            ser.close()
        except Exception:
            pass
    return lines, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ports", nargs="*", help="串口号，留空则自动探测")
    ap.add_argument("--secs", type=int, default=8, help="每块板读几秒")
    args = ap.parse_args()

    ports = args.ports or detect_ports()
    if not ports:
        print("[!] 没找到 ESP32 串口。")
        print("    提示: 板子插上后设备管理器应显示 'USB JTAG/serial debug unit'，")
        print("          蓝牙虚拟串口(COM3-COM6 之类)不是板子。")
        return 2

    print(f"[*] 探测到 {len(ports)} 个串口: {ports}")
    print(f"[*] 波特率 {BAUD}，每块读 {args.secs} 秒")
    print("=" * 66)

    verdicts = {}
    for port in ports:
        print(f"\n--- {port} ---")
        lines, err = read_port(port, args.secs)
        if err:
            print(f"  [!] {err}")
            verdicts[port] = ("NO_PORT", [err])
            continue
        if not lines:
            print("  [!] 串口能打开，但一行数据都没读到")
            print("      可能: 波特率不对 / 线是充电线 / 固件没在跑 / 没连上 WiFi")
            verdicts[port] = ("NO_DATA", ["没有任何输出"])
            continue

        # 打印前两行原始数据，方便肉眼核对格式
        for raw in lines[:2]:
            s = raw.strip()
            if len(s) > 120:
                s = s[:120] + " ..."
            print(f"  原始: {s}")

        verdict, evidence = classify(lines)
        verdicts[port] = (verdict, evidence)
        for e in evidence:
            print(f"  · {e}")

    print("\n" + "=" * 66)
    print("判定汇总:")
    for port, (v, ev) in verdicts.items():
        print(f"  {port:<8} {v}")
        for e in ev:
            print(f"           {e}")

    print("\n含义:")
    meanings = {
        "OK": "固件正常 —— 可以直接用，不用烧录。",
        "OLD_PUT_INT": "旧版 put_int bug（序号超 999 后错位）—— 必须重编译重刷。",
        "FAKE_CSI": "发的是占位数据（Arduino 版）—— 必须刷 ESP-IDF 版固件。",
        "BAD_WIDTH": "字段数不对 —— 固件格式与本项目不匹配。",
        "NO_DATA": "串口开着但没数据 —— 查波特率 / 接线 / 是否连上 WiFi。",
        "NO_PORT": "串口打不开 —— 查端口号 / 是否被别的程序占用。",
    }
    for v, m in meanings.items():
        print(f"  {v:<13} {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
