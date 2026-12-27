"""ESP32 实时动作识别服务

    3x ESP32 (串口) -> CSI 240 维 -> 滑窗 -> 降级适配模型 -> 动作类别 -> HTTP

接口
----
    GET  /api/state     当前动作 (最近一次推理结果)
    GET  /api/health    服务状态 (串口状态 / 帧率 / 推理耗时)
    POST /api/reset     清空缓冲, 重新开始

用法:
    python action_server.py --ckpt model/best_action.pth --ports COM3 COM4 COM5
    python action_server.py --ckpt model/best_action.pth --ports COM3 COM4 COM5 --port 8060
"""
import os
import sys
import time
import json
import argparse
import threading
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "model")
sys.path.insert(0, MODEL_DIR)

BOARD_WIDTH = 80
REAL_SUBS = 64
N_BOARDS = 3


# ----------------------------------------------------------------------
# 串口读取
# ----------------------------------------------------------------------
class BoardReader(threading.Thread):
    """读一块板, 解析 `seq,nsub,rssi,re,im,...` 格式, 输出 240 维幅度。"""

    def __init__(self, port, out_queue, board_id):
        super().__init__(daemon=True)
        self.port = port
        self.out_queue = out_queue
        self.board_id = board_id
        self.alive = False
        self.frames = 0
        self.errors = 0
        self.last_ts = 0.0
        self._stop = threading.Event()

    def run(self):
        try:
            import serial
        except ImportError:
            return
        try:
            ser = serial.Serial(self.port, 921600, timeout=0.05)
        except Exception:
            return
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = ser.read(4096)
            except Exception:
                self.errors += 1
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines[-1]
            for raw in lines[:-1]:
                if not raw:
                    continue
                parts = raw.decode("ascii", "ignore").split(",")
                # 字段数 = 3 + 2*nsub
                if len(parts) < 3 + 2 * REAL_SUBS:
                    self.errors += 1
                    continue
                try:
                    nsub = int(parts[1])
                    re = np.array([float(x) for x in parts[3:3 + 2 * nsub:2]])
                    im = np.array([float(x) for x in parts[4:4 + 2 * nsub:2]])
                except ValueError:
                    self.errors += 1
                    continue
                if len(re) < REAL_SUBS:
                    re = np.pad(re, (0, REAL_SUBS - len(re)))
                    im = np.pad(im, (0, REAL_SUBS - len(im)))
                amp = np.sqrt(re ** 2 + im ** 2)[:REAL_SUBS]
                self.frames += 1
                self.last_ts = time.time()
                self.out_queue.put((self.board_id, time.time(), amp))
        try:
            ser.close()
        except Exception:
            pass

    def stop(self):
        self._stop.set()


def detect_ports(n=3):
    """自动找 ESP32 串口。"""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    ports = []
    for p in list_ports.comports():
        desc = (p.description or "").lower()
        if "bluetooth" in desc or "bthenum" in str(p.device).lower():
            continue          # 蓝牙虚拟口能打开但永远没数据
        if p.vid is not None and p.pid is not None:
            if (p.vid, p.pid) in [(0x303A, 0x1001), (0x303A, 0x0002)]:
                ports.append(p.device)
    if len(ports) < n:
        extra = [p.device for p in list_ports.comports()
                 if "COM" in (p.device or "") and p.device not in ports
                 and "bluetooth" not in (p.description or "").lower()
                 and "bthenem" not in str(p.device).lower()]
        ports += extra
    return ports[:n]


# ----------------------------------------------------------------------
# 推理
# ----------------------------------------------------------------------
class ActionEngine:
    """三板对齐 -> 滑窗 -> 模型 -> 动作。"""

    def __init__(self, ckpt, device="cpu", window=None, vote=5, hold=0.6,
                 max_wait=0.25):
        import torch
        from models.adapter_model import AdapterPoseModel

        self.torch = torch
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        margs = blob.get("args", {})
        cm = blob.get("clean_meta", {})

        self.in_dim = int(cm.get("feature_dim", margs.get("dim", 156)))
        self.window = int(window or margs.get("window", 20))
        self.target_mode = margs.get("target_mode", "pose")
        self.n_actions = len(cm.get("action_names", [])) or 13
        self.action_names = cm.get("action_names", [])
        self.action_cn = cm.get("action_cn", {})

        # 清洗掩码: 直接用 checkpoint 里的, 不要自己重算
        if "live_index" in blob:
            self.live = np.asarray(blob["live_index"], dtype=np.int64)
        else:
            dead = set(cm.get("dead_columns", []))
            self.live = np.asarray(
                [b * BOARD_WIDTH + i for b in range(N_BOARDS) for i in range(REAL_SUBS)
                 if (b * REAL_SUBS + i) not in dead], dtype=np.int64)
        if len(self.live) != self.in_dim:
            print("[warn] 掩码长度 %d 与模型输入 %d 不一致" % (len(self.live), self.in_dim))

        n_sem = 11 if self.target_mode == "semantic" else 10
        self.model = AdapterPoseModel(in_dim=self.in_dim, n_actions=self.n_actions,
                                     target_mode=self.target_mode, n_semantic=n_sem)
        self.model.load_state_dict(blob["model"])
        self.model.to(device).eval()
        self.device = torch.device(device)

        # 三板对齐: 按时间戳取最近邻
        self.bufs = [collections.deque(maxlen=512) for _ in range(N_BOARDS)]
        self.lock = threading.Lock()
        self.frames = 0
        self.last_infer = 0.0
        self.infer_ms = 0.0
        self.window_buf = collections.deque(maxlen=self.window)
        self.vote_buf = collections.deque(maxlen=vote)
        self.current = None
        self.current_since = 0.0
        self.candidate = None
        self.candidate_since = 0.0
        self.hold = hold
        self.max_wait = max_wait
        self.last_result = None

    def push(self, board_id, ts, amp):
        with self.lock:
            self.bufs[board_id].append((ts, amp))
            self.frames += 1
            self._try_align_and_infer()

    def _aligned_frame(self):
        """取三板时间戳最接近的一帧。"""
        if any(len(b) == 0 for b in self.bufs):
            return None
        t0 = self.bufs[0][-1][0]
        best = None
        for b in range(1, N_BOARDS):
            # 找离 t0 最近的
            cand = min(self.bufs[b], key=lambda x: abs(x[0] - t0))
            if best is None:
                best = cand
            else:
                if abs(cand[0] - best[0]) > self.max_wait:
                    return None
                best = cand if abs(cand[0] - t0) < abs(best[0] - t0) else best
        if abs(best[0] - t0) > self.max_wait:
            return None
        return np.concatenate([b[-1][1] for b in self.bufs])

    def _try_align_and_infer(self):
        raw = self._aligned_frame()
        if raw is None:
            return
        # 清洗: 取活列
        seg = raw[self.live]
        self.window_buf.append(seg)
        if len(self.window_buf) < self.window:
            return

        x = np.stack(self.window_buf).T[None]        # (1, D, T)
        # 逐子载波 min-max (与训练一致)
        lo = x.min(axis=2, keepdims=True)
        hi = x.max(axis=2, keepdims=True)
        x = (x - lo) / np.where(hi - lo < 1e-12, 1.0, hi - lo)

        t0 = time.time()
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x.astype(np.float32)).to(self.device))
        logits = out[1] if isinstance(out, tuple) else out
        scores = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
        self.infer_ms = (time.time() - t0) * 1000
        self.last_infer = time.time()

        pred = int(scores.argmax())
        now = time.time()
        self.vote_buf.append(pred)
        counts = collections.Counter(self.vote_buf)
        winner, votes = counts.most_common(1)[0]
        ratio = votes / len(self.vote_buf)

        if self.current is None:
            self.current = winner
            self.current_since = now
        elif winner != self.current:
            if self.candidate != winner:
                self.candidate = winner
                self.candidate_since = now
            elif now - self.candidate_since >= self.hold:
                self.current = winner
                self.current_since = now
                self.candidate = None
        else:
            self.candidate = None

        name = self.action_names[self.current] if self.action_names else str(self.current)
        self.last_result = {
            "action": name,
            "action_cn": self.action_cn.get(name, ""),
            "confidence": float(scores[pred]),
            "raw_scores": {self.action_names[i] if self.action_names else str(i):
                           float(scores[i]) for i in range(len(scores))},
            "vote_ratio": float(ratio),
            "timestamp": now,
        }

    def state(self):
        return self.last_result or {"action": None, "action_cn": "",
                                     "confidence": 0.0, "raw_scores": {}}

    def health(self):
        with self.lock:
            buf_lens = [len(b) for b in self.bufs]
        return {
            "frames_received": self.frames,
            "board_buffer_lens": buf_lens,
            "window_filled": len(self.window_buf),
            "window_size": self.window,
            "infer_ms": round(self.infer_ms, 1),
            "last_infer_age_s": round(time.time() - self.last_infer, 2)
            if self.last_infer else None,
            "input_dim": self.in_dim,
            "target_mode": self.target_mode,
            "n_actions": self.n_actions,
        }


# ----------------------------------------------------------------------
# HTTP 服务
# ----------------------------------------------------------------------
def serve(engine, readers, port=8060):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                self._json(200, engine.state())
            elif self.path.startswith("/api/health"):
                h = engine.health()
                h["boards"] = [{"port": r.port, "frames": r.frames,
                                "errors": r.errors,
                                "alive": time.time() - r.last_ts < 2.0 if r.last_ts else False}
                               for r in readers]
                self._json(200, h)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.startswith("/api/reset"):
                engine.window_buf.clear()
                engine.vote_buf.clear()
                engine.current = None
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "not found"})

        def log_message(self, fmt, *a):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("\n服务已启动: http://0.0.0.0:%d/api/state" % port)
    print("  /api/state   当前动作")
    print("  /api/health  服务状态")
    print("  /api/reset   重置缓冲\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n停止")
    finally:
        for r in readers:
            r.stop()


def main():
    ap = argparse.ArgumentParser(description="ESP32 实时动作识别服务")
    ap.add_argument("--ckpt", default=os.path.join(MODEL_DIR, "best_action.pth"))
    ap.add_argument("--ports", nargs="*", default=[])
    ap.add_argument("--port", type=int, default=8060)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--window", type=int, default=0, help="覆盖窗口长度")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        sys.exit("权重不存在: %s" % args.ckpt)

    ports = args.ports
    if not ports:
        ports = detect_ports(3)
    if len(ports) < N_BOARDS:
        print("[warn] 只找到 %d 个串口: %s (期望 3 个)" % (len(ports), ports))
    ports = (list(ports) + [None] * N_BOARDS)[:N_BOARDS]

    engine = ActionEngine(args.ckpt, device=args.device,
                          window=args.window or None)

    q = __import__("queue").Queue(maxsize=4096)
    readers = []
    for i, p in enumerate(ports):
        if p is None:
            print("[warn] 板 %d 没串口, 该板将一直缺数据" % i)
            continue
        r = BoardReader(p, q, i)
        r.start()
        readers.append(r)
        print("板 %d -> %s" % (i, p))

    def pump():
        while True:
            bid, ts, amp = q.get()
            engine.push(bid, ts, amp)

    threading.Thread(target=pump, daemon=True).start()

    serve(engine, readers, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
