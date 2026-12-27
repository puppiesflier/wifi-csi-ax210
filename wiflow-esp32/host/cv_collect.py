"""CSI + CV (camera pose) synchronized capture for the ESP32-S3 rig.

The goal: produce training data that actually has pose labels. Everything
else in this directory records CSI with an *action class* label (still / wave
/ walk), which is enough for classification and useless for the 15-keypoint
regression WiFlow does. This tool records the keypoints too.

Three hardware realities shaped the design:

  1. **Two clocks.** CSI timestamps are taken on the host, right after the
     serial read. Pose timestamps are taken in the browser. On two different
     machines those clocks have no common origin, and a few hundred ms of
     skew is enough to put a raised arm against the wrong CSI window. So the
     page runs an NTP-style handshake against /api/sync and every pose sample
     is converted into host time before it is stored. On a single machine the
     measured offset is simply ~0 and the same code path still works.

  2. **Cameras need a secure context.** Browsers refuse getUserMedia on plain
     http:// for any host other than localhost. Phones and tablets are the
     whole point of a wireless pose rig, so the server speaks HTTPS with a
     self-signed certificate (generated on first run, LAN IP in the SAN).

  3. **The boards must be read on their own threads.** Three 921600-baud
     streams decode to ~76 fps each; a serial loop in the HTTP handler would
     stall the page. Every board gets a thread and a ring buffer. A board that
     is unplugged or wedged is reported by name instead of silently
     contributing zeros -- the old gui_collect.py managed to record 8
     segments of 0 frames because it never noticed it had opened one port.

Keypoint format matches upstream `repo/dataset.py` exactly:
  * 15 keypoints, the first 15 of OpenPose BODY_25
  * coords normalized to the same [0.1, 0.5] band the official data occupies
    (see NORMALIZE_NOTE below)
  * torso distance (kp2 <-> kp12) keeps its meaning, because PCK is computed
    by normalizing against it (upstream utils/metrics.py)

Usage:
  python -I cv_collect.py                       # HTTPS on all interfaces
  python -I cv_collect.py --http                # localhost only, no cert
  python -I cv_collect.py --secs 30 --ports /dev/ttyACM0 /dev/ttyACM1 /dev/ttyACM2

Output (.npz, one file per recording):
  csi   (N, 240)   float32  three boards x 64 subcarriers, resampled to 80 each
  ts    (N,)       float64  host receive time, seconds since epoch
  kps   (N, 15, 2) float32  pose interpolated onto each CSI timestamp
  vis   (N, 15)    float32  per-keypoint confidence, 0 where the camera lost it
  rssi  (N, 3)     int16    per-board RSSI
"""

import argparse
import collections
import datetime as dt
import glob
import json
import math
import os
import socket
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LLTF_SUB = 64
BOARD_WIDTH = 80
MODEL_WIDTH = BOARD_WIDTH * 3
N_KP = 15

# NORMALIZE_NOTE
# Upstream stores keypoints as `pixel / 1000` (dataset.py:139). The official
# captures were VGA-ish, so the person lands in roughly [0.1, 0.5] on both
# axes. We cannot reproduce "pixels" for an arbitrary webcam resolution, so we
# map normalized [0,1] coords onto a canonical 1000-px square and divide by
# 1000 -- same units, same band, independent of what camera is plugged in.
CANONICAL_PX = 1000.0


def resample_64_to_80(amp):
    """Tile 64 measured subcarriers up to 80.

    Same deliberate simplification as record_multi.py: repeating samples keeps
    every measured value and pads the width so the upstream grouped conv
    (groups=20) accepts it. Interpolating would invent values the radio never
    measured.
    """
    a = np.asarray(amp, dtype=np.float32)
    if len(a) == BOARD_WIDTH:
        return a
    if len(a) >= BOARD_WIDTH:
        return a[:BOARD_WIDTH]
    reps = int(np.ceil(BOARD_WIDTH / len(a)))
    return np.tile(a, reps)[:BOARD_WIDTH]


def detect_serial_ports():
    """自动探测 3 块 ESP32-S3 的串口。

    Windows: COM3 / COM4 / COM5 (设备管理器里的"USB JTAG/serial debug unit")
    Linux:   /dev/ttyACM0..2

    注意: 蓝牙串口 (BTHENUM) 也占 COM 号, 且**能打开但永远没数据**,
    会被误当成板子 —— 表现为"帧率 0、累计帧 0"却看不出原因。
    判据用硬件 ID (p.hwid), 因为中文描述里含"蓝牙", 英文匹配不可靠。
    """
    if os.name == "nt":
        found = []
        try:
            from serial.tools import list_ports
            for p in list_ports.comports():
                hwid = (p.hwid or "").upper()
                desc = (p.description or "").upper()
                # 蓝牙虚拟串口: 能打开但永远没数据, 必须排除
                if "BTHENUM" in hwid or "蓝牙" in desc:
                    continue
                # ESP32-S3 的 USB JTAG/serial debug unit 带 vid/pid
                if p.vid is not None and p.pid is not None:
                    found.append(p.device)
            if found:
                return sorted(found)[:3]
            # 没有带 vid/pid 的 USB 串口 -> 本机没插板子。
            # **不要**退化到"枚举 COM1..32 试开", 那会把蓝牙虚拟口也收进来,
            # 表现为"板子 ok 但帧率 0", 排查方向完全被带偏。
            return []
        except Exception:
            pass

        # 退化: 枚举 COM1..COM32 (跳过打不开的)
        import serial
        cands = []
        for i in range(1, 33):
            name = f"COM{i}"
            try:
                serial.Serial(name, 921600, timeout=0.05).close()
                cands.append(name)
            except Exception:
                pass
        return sorted(cands)[:3]

    return sorted(glob.glob("/dev/ttyACM*"))[:3]


class Board(threading.Thread):
    """One ESP32-S3 on a serial port. Decodes frames, keeps a bounded history."""

    HIST_SECS = 60.0
    STALE_SECS = 3.0

    def __init__(self, port, baud=921600):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.lock = threading.Lock()
        self.history = collections.deque()   # (t, amp64) for the live trace
        self.recording = False
        self._rec = []                       # (t, amp64) during a recording
        self.stop_flag = False
        self.error = ""
        self.total = 0
        self.rejected = 0
        self.rssi = 0
        self.reconnects = 0

    def run(self):
        """Read frames, reopening the port if the OS yanks it away.

        `device reports readiness to read but returned no data (...) multiple
        access on port` means another process grabbed the tty, or the board
        re-enumerated on USB. Both are transient and both used to kill the
        reader for the rest of the session, which turned one hiccup into an
        entire recording with a dead board. So: close, back off, retry.
        Frames are simply missing for the gap, and align_boards already
        drops unpaired rows.
        """
        import serial

        backoff = 1.0
        while not self.stop_flag:
            ser = None
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.3)
                time.sleep(0.2)
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass
                self.reconnects += 1
                self.error = ""

                while not self.stop_flag:
                    try:
                        raw = ser.readline()
                    except Exception as e:
                        self.error = f"read: {type(e).__name__}: {e}"
                        break
                    if raw:
                        self._consume(raw)

            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            finally:
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

            if self.stop_flag:
                break
            # a read failed but the port may reopen cleanly
            time.sleep(1.0)

    def _consume(self, raw):
        line = raw.decode("utf-8", "ignore").strip()
        if not line or line.startswith("#"):
            return
        p = line.split(",")
        if len(p) < 4:
            self.rejected += 1
            return

        # Field 0 is the sequence number. Firmware built before the put_int
        # fix emits a corrupted counter once it passes 999 ("G82", "H00"), so
        # do NOT gate the frame on parsing it: the sequence carries no data,
        # only ordering, and we time-stamp on arrival anyway.
        # Field 1 (subcarrier count) and the fixed width are what identify a
        # real frame, and those are still trustworthy.
        try:
            n = int(p[1])
        except ValueError:
            # Some corrupt lines also bleed into field 1; fall back to the
            # width, which is fixed by the firmware.
            if len(p) == 3 + 2 * LLTF_SUB:
                n = LLTF_SUB
            else:
                self.rejected += 1
                return
        # the firmware emits a fixed width; anything else is not a CSI frame
        if n != LLTF_SUB or len(p) != 3 + 2 * n:
            self.rejected += 1
            return
        try:
            v = [int(x) for x in p[3:3 + 2 * n]]
        except ValueError:
            self.rejected += 1
            return

        re_ = np.asarray(v[0::2], dtype=np.float32)
        im_ = np.asarray(v[1::2], dtype=np.float32)
        amp = np.sqrt(re_ ** 2 + im_ ** 2)
        now = time.time()

        try:
            rssi = int(p[2])
        except ValueError:
            rssi = 0

        with self.lock:
            self.total += 1
            self.rssi = rssi
            self.history.append((now, amp, rssi))
            cutoff = now - self.HIST_SECS
            while self.history and self.history[0][0] < cutoff:
                self.history.popleft()
            if self.recording:
                self._rec.append((now, amp, rssi))

    # -- recording control ------------------------------------------------
    def start_rec(self):
        with self.lock:
            self._rec = []
            self.recording = True

    def stop_rec(self):
        with self.lock:
            self.recording = False
            rec = self._rec
            self._rec = []
            return rec

    def recent_energy(self, secs=1.0):
        """Motion energy over the last `secs`, as temporal variance.

        The previous version took the MEDIAN of adjacent-frame differences.
        That measures per-frame noise, not motion: noise is present in every
        frame at a roughly constant level, so the median sits at the noise
        floor no matter how violently someone moves. Motion shows up as a
        sustained change in the channel over many frames, and a median over
        pairwise diffs averages exactly that away.

        Measured on this rig, rest and heavy motion both scored ~1.1 with the
        old metric -- a 1.02x ratio, i.e. no discrimination at all. The same
        captures show a clear separation under temporal variance, because
        variance over a window integrates real movement while per-frame noise
        averages toward its constant power.

        Returns the mean across subcarriers of each subcarrier's temporal
        standard deviation. Higher = more movement.
        """
        cut = time.time() - secs
        with self.lock:
            fr = [a for (t, a, _r) in self.history if t >= cut]
        if len(fr) < 3:
            return 0.0
        A = np.stack(fr)
        # per-subcarrier temporal std, averaged. Subcarriers that never carry
        # energy (the 12 the firmware zeroes) contribute 0 and are harmless.
        return float(np.mean(np.std(A, axis=0)))

    def status(self):
        with self.lock:
            n = self.total
            rej = self.rejected
            rssi = self.rssi
            err = self.error
            last = self.history[-1][0] if self.history else 0.0
            if len(self.history) >= 2:
                span = self.history[-1][0] - self.history[0][0]
                fps = (len(self.history) - 1) / span if span > 0 else 0.0
            else:
                fps = 0.0
        # A dead reader leaves the history frozen, so the rolling-average fps
        # would keep reporting the last healthy value forever. Anything that
        # has not produced a frame in STALE_SECS is reported as stalled.
        age = time.time() - last if last else float("inf")
        alive = not err and age <= self.STALE_SECS
        if not err and age > self.STALE_SECS:
            err = f"no frames for {age:.1f}s"
        return {"port": self.port, "ok": not err, "alive": alive, "err": err,
                "frames": n, "rejected": rej,
                "fps": round(fps, 1) if alive else 0.0,
                "rssi": rssi}


def align_boards(recs, tol=0.12):
    """Align the three boards' frames on host receive time.

    CSI is only a joint measurement if all three boards sampled the channel at
    roughly the same instant. Walk the board with the fewest frames and for
    each of its timestamps take the nearest frame from the others; anything
    more than `tol` seconds away drops the row.
    """
    recs = [r for r in recs if r]
    if len(recs) < 3:
        return (np.zeros((0, MODEL_WIDTH), np.float32), np.zeros((0,), np.float64),
                np.zeros((0, 3), np.int16))

    ref_i = int(np.argmin([len(r) for r in recs]))
    ref = recs[ref_i]
    cursors = [0] * len(recs)

    rows, ts, rssi_rows = [], [], []
    for t_ref, _amp, _rssi in ref:
        picked = []
        picked_rssi = [0] * len(recs)
        ok = True
        for i, stock in enumerate(recs):
            if i == ref_i:
                picked.append(_amp)
                picked_rssi[i] = _rssi
                continue
            c = cursors[i]
            while c + 1 < len(stock) and abs(stock[c + 1][0] - t_ref) < abs(stock[c][0] - t_ref):
                c += 1
            cursors[i] = c
            if abs(stock[c][0] - t_ref) > tol:
                ok = False
                break
            picked.append(stock[c][1])
            picked_rssi[i] = stock[c][2]
        if not ok:
            continue
        rows.append(np.concatenate([resample_64_to_80(a) for a in picked]))
        ts.append(t_ref)
        rssi_rows.append(picked_rssi)

    if not rows:
        return (np.zeros((0, MODEL_WIDTH), np.float32), np.zeros((0,), np.float64),
                np.zeros((0, 3), np.int16))

    csi = np.stack(rows).astype(np.float32)
    ts = np.asarray(ts, dtype=np.float64)
    # Per-board RSSI carried through alignment. This used to be a hard-coded
    # zeros array, so every saved file claimed rssi 0 even though the firmware
    # reports it on every line -- which made it impossible to tell afterwards
    # how strong the link was, or whether something had blocked the path.
    rssi = np.asarray(rssi_rows, dtype=np.int16)
    return csi, ts, rssi


def interpolate_pose(pose_t, pose_kp, pose_vis, target_t):
    """Linearly interpolate pose samples onto the CSI frame timestamps.

    Returns (kps (N,15,2), vis (N,15)) plus a mask of rows that had camera
    coverage on both sides. A CSI frame outside the camera's coverable span is
    dropped rather than extrapolated -- guessing a pose is worse than a shorter
    recording.
    """
    n = len(target_t)
    kps = np.full((n, N_KP, 2), np.nan, np.float32)
    vis = np.zeros((n, N_KP), np.float32)
    if len(pose_t) < 2:
        return kps, vis, np.zeros(n, bool)

    pt = np.asarray(pose_t, dtype=np.float64)
    order = np.argsort(pt)
    pt = pt[order]
    pk = np.asarray(pose_kp, dtype=np.float32)[order]
    pv = np.asarray(pose_vis, dtype=np.float32)[order]

    covered = np.zeros(n, bool)
    for i, t in enumerate(target_t):
        if t < pt[0] or t > pt[-1]:
            continue
        j = int(np.searchsorted(pt, t, side="right"))
        j = min(max(j, 1), len(pt) - 1)
        t0, t1 = pt[j - 1], pt[j]
        a = 0.0 if t1 <= t0 else float((t - t0) / (t1 - t0))
        # a keypoint the camera did not see at either end stays at NaN
        v = np.minimum(pv[j - 1], pv[j])
        kps[i] = (1 - a) * pk[j - 1] + a * pk[j]
        vis[i] = v
        covered[i] = True
    return kps, vis, covered


def resample_to_fps(csi, ts, kps, vis, rssi, target_fps):
    """Resample the aligned stream onto a uniform `target_fps` grid.

    Why this exists: three boards give ~65 fps, but the model consumes
    20-frame windows. At 65 fps a window spans 0.31 s; at 30 fps it spans
    0.67 s. The official dataset's capture rate is not documented anywhere in
    the upstream repo, so the time span a 20-frame window represents is not
    something we can copy -- we can only pin it explicitly and record what we
    chose. Uniform resampling makes that choice real instead of accidental.

    kps is interpolated linearly, vis takes the lower of the bracketing
    samples (a keypoint counts as visible only if both ends saw it), and csi
    is nearest-neighbour -- CSI is a measurement, and averaging two radio
    snapshots produces a frame that was never actually received.
    """
    if target_fps is None or target_fps <= 0 or len(ts) < 2:
        return csi, ts, kps, vis, rssi

    step = 1.0 / float(target_fps)
    t0, t1 = float(ts[0]), float(ts[-1])
    grid = np.arange(t0, t1 + 1e-9, step)
    if len(grid) < 2:
        return csi, ts, kps, vis, rssi

    idx = np.searchsorted(ts, grid)
    idx = np.clip(idx, 1, len(ts) - 1)
    t_lo, t_hi = ts[idx - 1], ts[idx]

    def lerp(a, b, w):
        return a + (b - a) * w

    w = ((grid - t_lo) / np.maximum(t_hi - t_lo, 1e-9)).reshape(
        (-1,) + (1,) * (kps.ndim - 1))
    kps_r = lerp(kps[idx - 1], kps[idx], w)
    vis_r = np.minimum(vis[idx - 1], vis[idx])
    csi_r = csi[idx]
    rssi_r = rssi[idx]
    return csi_r.astype(np.float32), grid, kps_r.astype(np.float32), \
        vis_r.astype(np.float32), rssi_r.astype(np.int16)


class Session:
    """Shared capture state: boards, live pose stream, recording span."""

    def __init__(self, ports, out_dir):
        self.lock = threading.Lock()
        self.boards = [Board(p) for p in ports]
        self.out_dir = out_dir
        self.phase = "idle"          # idle | recording | done
        self.t_start = 0.0
        self.t_end = 0.0
        self.pose = []               # (host_t, kp(15,2), vis(15))
        self.trace = []
        self.message = ""
        self.last_saved = None
        self.clock_offset = 0.0      # server_time - client_time, seconds
        self.clock_skew_ms = 0.0     # residual of the correction, ms
        self.tol = 0.12
        self.target_fps = 0.0        # 0 = keep the native ~65 fps stream

    def start(self):
        with self.lock:
            self.pose = []
            self.phase = "recording"
            self.t_start = time.time()
            self.t_end = 0.0
            self.message = "采集进行中"
        for b in self.boards:
            b.start_rec()

    def stop(self):
        with self.lock:
            self.t_end = time.time()
            self.phase = "done"
        recs = [b.stop_rec() for b in self.boards]

        csi, ts, rssi = align_boards(recs, self.tol)
        with self.lock:
            pose = list(self.pose)

        if len(csi) == 0:
            # Say WHICH board is at fault and why. "check that every board is
            # streaming" made the user diagnose three ports by hand while the
            # actual answer was already in the status dict.
            per_board = []
            for b, rec in zip(self.boards, recs):
                st = b.status()
                if len(rec) == 0:
                    why = st["err"] or "recorded 0 frames"
                    per_board.append(f"{st['port']}: {why}")
            detail = "; ".join(per_board) or "no board produced any frames"
            with self.lock:
                self.message = "没有对齐出任何 CSI 帧"
            return {"saved": None, "csi_frames": 0,
                    "boards": [b.status() for b in self.boards],
                    "error": f"没有可对齐的 CSI 帧 — {detail}"}

        if pose:
            pose_t = [p[0] for p in pose]
            pose_kp = [p[1] for p in pose]
            pose_vis = [p[2] for p in pose]
            kps, vis, covered = interpolate_pose(pose_t, pose_kp, pose_vis, ts)
        else:
            kps = np.full((len(ts), N_KP, 2), np.nan, np.float32)
            vis = np.zeros((len(ts), N_KP), np.float32)
            covered = np.zeros(len(ts), bool)

        n_drop = int((~covered).sum())
        csi, ts, rssi = csi[covered], ts[covered], rssi[covered]
        kps, vis = kps[covered], vis[covered]

        if len(csi) == 0:
            with self.lock:
                self.message = "CSI 与摄像头时间没有重叠"
            return {"saved": None, "csi_frames": 0,
                    "boards": [b.status() for b in self.boards],
                    "error": "no overlap between CSI and camera timestamps; "
                             "check the clock sync panel"}

        fps_raw = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0.0
        csi, ts, kps, vis, rssi = resample_to_fps(
            csi, ts, kps, vis, rssi, self.target_fps)
        fps_out = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0.0

        out_dir = self.out_dir
        os.makedirs(out_dir, exist_ok=True)
        name = f"cv_{dt.datetime.now():%Y%m%d_%H%M%S}.npz"
        path = os.path.join(out_dir, name)
        np.savez_compressed(
            path, csi=csi, ts=ts, kps=kps, vis=vis, rssi=rssi,
            meta=np.array([json.dumps({
                "keypoint_scale": 1.0,
                "canonical_px": CANONICAL_PX,
                "keypoints": 15,
                "order": "BODY_25[:15]",
                "tol": self.tol,
                "target_fps": self.target_fps,
                "fps_native": fps_raw,
                "dropped_frames": n_drop,
                "clock_offset": self.clock_offset,
                "clock_skew_ms": self.clock_skew_ms,
                "boards": [b.port for b in self.boards],
            })]),
        )

        torso = np.linalg.norm(kps[:, 2] - kps[:, 12], axis=1)
        # Per-keypoint visibility, split the way the data actually fails: legs
        # silently drop out when the camera frames only the upper body. The
        # page blocks that before recording, but a session can drift out of
        # frame mid-recording, so the saved file must carry the verdict too.
        vis_up = float(np.nanmean(vis[:, [1, 2, 3, 5, 6, 8]])) if vis.size else 0.0
        vis_leg = float(np.nanmean(vis[:, [9, 10, 11, 12, 13, 14]])) if vis.size else 0.0
        torso_ok = bool(np.nanmedian(torso) > 0.05) if len(torso) else False
        warnings = []
        if vis_leg < 0.4:
            warnings.append(
                f"腿部关键点可见度仅 {vis_leg*100:.0f}% — 下半身基本没拍到，"
                f"6/15 个关键点不可信，这份数据不适合训练姿态模型")
        if not torso_ok:
            warnings.append("躯干尺度过小，标定可能失效")

        summary = {
            "saved": path,
            "csi_frames": int(len(csi)),
            "dropped_frames": n_drop,
            "duration": float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
            "fps": float(fps_out),
            "fps_raw": float(fps_raw),
            "target_fps": self.target_fps,
            "pose_samples": len(pose),
            "torso_median": float(np.nanmedian(torso)) if len(torso) else 0.0,
            "vis_mean": float(np.nanmean(vis)) if vis.size else 0.0,
            "vis_upper": vis_up,
            "vis_legs": vis_leg,
            "clock_offset_ms": round(self.clock_offset * 1000.0, 1),
            "clock_skew_ms": round(self.clock_skew_ms, 1),
            "warnings": warnings,
            "boards": [b.status() for b in self.boards],
        }
        with self.lock:
            self.message = f"已保存 {name}（{len(csi)} 帧）"
            self.last_saved = summary
        return summary

    def snap(self):
        with self.lock:
            return {
                "phase": self.phase,
                "message": self.message,
                "pose_samples": len(self.pose),
                "elapsed": (time.time() - self.t_start) if self.phase == "recording" else 0.0,
                "trace": self.trace[-150:],
                "boards": [b.status() for b in self.boards],
                "clock_offset_ms": round(self.clock_offset * 1000.0, 1),
                "clock_skew_ms": round(self.clock_skew_ms, 1),
                "last_saved": self.last_saved,
            }


def local_ips():
    """This machine's non-loopback IPv4 addresses, best effort.

    Used both for the certificate SAN and for printing the URLs a phone can
    actually open. Virtual interfaces (docker, VPN tunnels) are included
    because we cannot tell which one is reachable from the phone -- printing
    all of them lets the user pick instead of guessing wrong.
    """
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    return sorted(ips)


def cert_covers_ips(cert_path, ips):
    """Check whether the certificate's SAN already lists every given IP.

    A self-signed cert is only usable if the address the phone actually
    types is in the SAN. When the machine changes network the IP changes,
    the old cert no longer matches, and the browser refuses the page without
    offering a way past it. Regenerating is cheaper than debugging that.
    """
    if not ips:
        return True
    try:
        from cryptography import x509
        with open(cert_path, "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())
        san = cert.extensions.get_extension_for_class(
            x509.SubjectAlternativeName).value
        covered = {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    except Exception:
        return False
    return all(ip in covered for ip in ips)


def make_cert(cert_path, key_path):
    """Self-signed cert with this machine's LAN IP in the SAN.

    Browsers only expose getUserMedia in a secure context, so phones must hit
    https:// and will see a warning. The SAN has to include the IP or Chrome
    refuses outright even after the warning is accepted.

    Two backends, because the openssl CLI is not reliably present on Windows
    and its default config path often points at a file that does not exist:

      1. the `cryptography` package (pure Python, already a torch dependency,
         so it is present wherever the training side is installed)
      2. the `openssl` CLI, as a fallback

    The CLI used to be the only backend, which made phone capture fail at
    startup on a machine whose openssl could not find its own config file.
    """
    ips = local_ips()

    os.makedirs(os.path.dirname(cert_path), exist_ok=True)
    san_ips = sorted(ips) if ips else ["127.0.0.1"]

    if _make_cert_cryptography(cert_path, key_path, san_ips):
        return cert_path, key_path, sorted(ips)

    san = ",".join(f"IP:{ip}" for ip in san_ips)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-keyout", key_path, "-out", cert_path, "-days", "825",
         "-subj", "/CN=wiflow-cv-capture",
         "-addext", f"subjectAltName={san},IP:127.0.0.1,DNS:localhost",
         "-addext", "basicConstraints=critical,CA:FALSE"],
        check=True, capture_output=True,
    )
    return cert_path, key_path, sorted(ips)


def _make_cert_cryptography(cert_path, key_path, san_ips):
    """Generate the self-signed cert with the `cryptography` package.

    Returns True on success, False if the package is unavailable. Kept
    separate from make_cert so that failure is a normal return value rather
    than an exception -- the caller falls back to the CLI.
    """
    try:
        import datetime
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except Exception:
        return False

    try:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "wiflow-cv-capture")
        ])
        now = datetime.datetime.now(datetime.timezone.utc)
        san = [x509.IPAddress(ipaddress.ip_address(ip)) for ip in san_ips]
        san.append(x509.DNSName("localhost"))
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None),
                           critical=True)
            .sign(key, hashes.SHA256())
        )
        with open(cert_path, "wb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))
        with open(key_path, "wb") as f:
            f.write(key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            ))
        return True
    except Exception:
        return False


SESSION = None
HERE_HTML = os.path.join(HERE, "cv_collect.html")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except Exception:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            try:
                with open(HERE_HTML, "rb") as f:
                    body = f.read()
            except OSError as e:
                return self._send(500, json.dumps({"error": str(e)}))
            return self._send(200, body, "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(200, json.dumps(SESSION.snap()))
        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        u = urlparse(self.path)

        if u.path == "/api/sync":
            # NTP-style: the client's t0 arrived just before the body was read.
            # We stamp with the same clock the serial threads use (time.time()).
            t1 = time.time()
            d = self._read_json()
            return self._send(200, json.dumps({
                "server_time": t1,
                "echo": d.get("client_time"),
            }))

        if u.path == "/api/pose":
            d = self._read_json()
            offset = float(d.get("offset", 0.0))
            # Residual of the clock correction, measured by the client as the
            # spread of its offset probes. This is the misalignment that
            # survives the correction, and it is what a recording's quality
            # actually depends on -- the offset itself is just how far apart
            # the two system clocks are.
            skew_ms = float(d.get("skew_ms", 0.0))
            samples = d.get("samples") or []
            added = 0
            with SESSION.lock:
                SESSION.clock_offset = offset
                SESSION.clock_skew_ms = skew_ms
                recording = SESSION.phase == "recording"
                if recording:
                    for s in samples:
                        try:
                            # `s["t"]` is ALREADY in host time.
                            #
                            # The browser converts to host time before
                            # uploading: it stamps
                            #   (performance.timeOrigin + performance.now())/1000 + clockOffset
                            # and sends that as `t`. Adding `offset` again here
                            # applied the conversion twice, so every pose
                            # landed `offset` seconds away from where it
                            # was really captured.
                            #
                            # On a laptop the offset is ~1 ms, so the double
                            # application was invisible. Across devices it is
                            # not: a phone whose clock ran 1352 ms behind the
                            # PC put every pose 1352 ms away from its CSI
                            # frame -- a full body-movement cycle, i.e. the
                            # labels were attached to the wrong moment.
                            t_host = float(s["t"])
                            kp = np.asarray(s["kp"], dtype=np.float32).reshape(N_KP, 2)
                            vis = np.asarray(s["vis"], dtype=np.float32).reshape(N_KP)
                        except Exception:
                            continue
                        SESSION.pose.append((t_host, kp, vis))
                        added += 1
            return self._send(200, json.dumps({"ok": True, "added": added,
                                               "recording": recording}))

        if u.path == "/api/start":
            SESSION.start()
            return self._send(200, json.dumps({"ok": True}))

        if u.path == "/api/stop":
            res = SESSION.stop()
            return self._send(200, json.dumps(res))

        return self._send(404, json.dumps({"error": "not found"}))


def tracer(session):
    """Feed the live motion-energy trace while idle or recording."""
    while True:
        e = [b.recent_energy(1.0) for b in session.boards]
        with session.lock:
            session.trace.append(round(float(np.mean(e)), 3) if e else 0.0)
            if len(session.trace) > 400:
                del session.trace[:200]
        time.sleep(0.25)


def main():
    global SESSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", nargs="*", default=None)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--serve-port", type=int, default=8050)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--http", action="store_true",
                    help="plain HTTP, localhost only (no camera on other devices)")
    ap.add_argument("--cert-dir", default=os.path.join(HERE, "..", ".cert"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "cv"))
    ap.add_argument("--tol", type=float, default=0.12)
    ap.add_argument("--target-fps", type=float, default=0.0,
                    help="resample the aligned stream to this rate (0 = native "
                         "~65 fps). Set it to fix what a 20-frame window spans.")
    a = ap.parse_args()

    ports = a.ports or detect_serial_ports()
    if len(ports) != 3:
        # 不因为板子数量不足而拒绝启动 —— 界面本身有价值 (看姿态推理/标定/可见度),
        # 而且"板子少"与"板子全坏"是两种完全不同的故障, 都要能打开界面排查。
        # 关键: 不要把蓝牙虚拟串口算进来 (它能打开但永远没数据)。
        print(f"[warn] 需要 3 块板, 当前检测到 {len(ports)}: {ports}")
        if not ports:
            print("       本机没有检测到 ESP32 (USB 串口)。")
            print("       插上板子后可用 --ports COM3 COM4 COM5 显式指定。")
        else:
            print("       可用 --ports 显式指定, 例如 --ports COM3 COM4 COM5")
        print("       继续启动界面 (采集时会因为没有可用 CSI 而无法保存有效数据)。")

    SESSION = Session(ports, a.out)
    SESSION.tol = a.tol
    SESSION.target_fps = a.target_fps
    for b in SESSION.boards:
        b.start()
    time.sleep(1.5)
    threading.Thread(target=tracer, args=(SESSION,), daemon=True).start()

    scheme = "http"
    server = ThreadingHTTPServer((a.host, a.serve_port), Handler)

    if not a.http:
        cert = os.path.join(a.cert_dir, "cert.pem")
        key = os.path.join(a.cert_dir, "key.pem")
        # The cert bakes in this machine's LAN IPs, so it goes stale the
        # moment the machine moves to another network (dorm -> lab, or a
        # phone hotspot). Chrome then refuses the page outright -- no
        # "proceed anyway" button -- and the symptom looks like "the phone
        # cannot open the page at all". Regenerate whenever the current IPs
        # are not all covered.
        if (not (os.path.exists(cert) and os.path.exists(key))
                or not cert_covers_ips(cert, local_ips())):
            if os.path.exists(cert):
                print("证书与当前网络不匹配，重新生成…")
            else:
                print("生成自签证书…")
            make_cert(cert, key)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    for b in SESSION.boards:
        st = b.status()
        mark = "ok " if st["ok"] else "ERR"
        print(f"  [{mark}] {st['port']}  frames={st['frames']}  "
              f"fps={st['fps']}  {st['err']}")

    bad = [b.port for b in SESSION.boards if not b.status()["ok"]]
    if bad:
        print(f"\n警告: 以下板子打不开 {bad}")
        print("      这几块不会贡献数据，录出来的帧会因此变少。\n")

    print(f"\n{'='*52}")
    print(f"本机摄像头:  {scheme}://127.0.0.1:{a.serve_port}/")
    if scheme == "https":
        lan = [ip for ip in local_ips() if not ip.startswith("127.")]
        for ip in lan:
            print(f"手机/平板:   https://{ip}:{a.serve_port}/")
        print("\n手机/平板首次访问会提示证书不受信任，选择“继续访问”即可。")
        print("（不选“继续”浏览器会禁用摄像头。）")
    else:
        print("\n当前是 --http 模式：只有本机能用摄像头。")
        print("要用手机/平板当摄像头，去掉 --http 重新启动。")
    print(f"{'='*52}")
    print(f"输出目录: {os.path.abspath(a.out)}")
    print("Ctrl-C 停止\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n停止中…")
    finally:
        for b in SESSION.boards:
            b.stop_flag = True


if __name__ == "__main__":
    main()
