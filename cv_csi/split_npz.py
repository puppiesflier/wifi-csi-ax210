"""把 cv_csi/cv_csi 下的采集记录按"倒数第N秒"切成动作片段, 输出到 cv_csi/tata。

划分规则
--------
* 单动作类别 (front_walk 前后走 / left_and_right_walk 左右走 / lie 躺下):
  一个 npz 就是一个完整动作, 不切分, 整份拷到 tata/<类别>/。
* 三动作类别 (bend / both_lift / left_lift / left_turn / right_lift /
  right_turn / sit / squat / stand): 以 npz 末帧时间为基准切三段
      段1 = 倒数26s -> 倒数17s
      段2 = 倒数16s -> 倒数7s
      段3 = 倒数6s  -> 末帧
* 采集失败 (无 npz) 的目录: 在 tata/<类别>/ 下建同名空文件夹。

输出
----
tata/<类别>/<受试者目录>_<段号>.npz   (三动作类别)
tata/<类别>/<受试者目录>.npz         (单动作类别)
tata/<类别>/<受试者目录>/             (采集失败, 空目录)
tata/manifest.csv                     (切片清单)
"""
import csv
import json
import os
import re
import shutil

import numpy as np

SOURCE = r"D:\WiFi-CSI\cv_csi\cv_csi"
OUT = r"D:\WiFi-CSI\cv_csi\tata"

# 一个 npz 即一个动作, 不切分
SINGLE_ACTIONS = ("front_walk", "left_and_right_walk", "lie")
# 三段动作, 相对 npz 末帧的起止秒数
SEGMENTS = ((26.0, 17.0), (16.0, 7.0), (6.0, 0.0))
ALL_ACTIONS = SINGLE_ACTIONS + (
    "bend", "both_lift", "left_lift", "left_turn",
    "right_lift", "right_turn", "sit", "squat", "stand",
)


def split_source_name(name):
    """'2left_and_right_walk1' -> ('2', 'left_and_right_walk', '1')"""
    m = re.match(r"^(\d+)(.*)$", name)
    subject, rest = m.group(1), m.group(2)
    for act in sorted(ALL_ACTIONS, key=len, reverse=True):
        if rest.startswith(act):
            return subject, act, rest[len(act):]
    raise ValueError("无法解析动作名: " + name)


def write_npz(dst, arrays, meta):
    arrays["meta"] = np.array([json.dumps(meta, ensure_ascii=False)])
    np.savez_compressed(dst, **arrays)


def slice_segment(raw, start, end, meta_extra, dst):
    """按绝对时间 [start, end] 切片, 保留原始字段, 追加切���信息到 meta。"""
    ts = raw["ts"].astype(np.float64)
    mask = (ts >= start) & (ts <= end)
    idx = np.flatnonzero(mask)
    if len(idx) < 20:
        return None

    arrays = {}
    for key in ("csi", "ts", "kps", "vis", "rssi"):
        if key in raw.files:
            arrays[key] = np.asarray(raw[key])[mask]

    try:
        meta = json.loads(str(raw["meta"][0]))
    except Exception:
        meta = {}
    meta.update(meta_extra)
    meta["segment_start_sec"] = float(ts[idx[0]] - ts[0])
    meta["segment_end_sec"] = float(ts[idx[-1]] - ts[0])
    meta["segment_duration_sec"] = float(ts[idx[-1]] - ts[idx[0]])
    meta["segment_frames"] = int(len(idx))

    write_npz(dst, arrays, meta)
    return dict(frames=int(len(idx)), start_sec=float(ts[idx[0]] - ts[0]),
                end_sec=float(ts[idx[-1]] - ts[0]),
                duration_sec=float(ts[idx[-1]] - ts[idx[0]]))


def main():
    if os.path.isdir(OUT) and os.listdir(OUT):
        raise SystemExit("输出目录非空, 请先清空: " + OUT)
    os.makedirs(OUT, exist_ok=True)

    rows = []
    for name in sorted(os.listdir(SOURCE)):
        src_dir = os.path.join(SOURCE, name)
        if not os.path.isdir(src_dir) or name == "usb_camera":
            continue
        subject, action, index = split_source_name(name)
        act_dir = os.path.join(OUT, action)
        os.makedirs(act_dir, exist_ok=True)

        npzs = sorted(f for f in os.listdir(src_dir) if f.endswith(".npz"))
        if not npzs:
            # 采集失败: 建同名空文件夹
            empty = os.path.join(act_dir, name)
            os.makedirs(empty, exist_ok=True)
            rows.append(dict(source_dir=name, subject=subject, action=action,
                             repetition=index, status="collection_failed_empty_dir",
                             output=os.path.relpath(empty, OUT).replace("\\", "/"),
                             source_file="", frames=0, duration_sec=0.0))
            print("%-22s 采集失败 -> 建空目录" % name)
            continue

        for npz_name in npzs:
            src = os.path.join(src_dir, npz_name)
            raw = np.load(src, allow_pickle=True)
            ts = raw["ts"].astype(np.float64)
            end_all = float(ts[-1])

            if action in SINGLE_ACTIONS:
                dst = os.path.join(act_dir, "%s.npz" % name)
                arrays = {k: np.asarray(raw[k]) for k in raw.files if k != "meta"}
                try:
                    meta = json.loads(str(raw["meta"][0]))
                except Exception:
                    meta = {}
                meta.update(source_file=npz_name, source_dir=name,
                            collection_group=int(subject), action=action,
                            segmentation="single_action_not_split",
                            segment_start_sec=0.0,
                            segment_end_sec=float(end_all - ts[0]),
                            segment_duration_sec=float(end_all - ts[0]),
                            segment_frames=int(len(ts)))
                write_npz(dst, arrays, meta)
                rows.append(dict(source_dir=name, subject=subject, action=action,
                                 repetition=index, status="single_action_whole_file",
                                 output=os.path.relpath(dst, OUT).replace("\\", "/"),
                                 source_file=npz_name, frames=int(len(ts)),
                                 duration_sec=round(float(end_all - ts[0]), 3)))
                print("%-22s 单动作不切分 -> %s" % (name, os.path.basename(dst)))
                continue

            for seg_id, (cnt_from, cnt_to) in enumerate(SEGMENTS, start=1):
                start = end_all - cnt_from
                end = end_all - cnt_to
                dst = os.path.join(act_dir, "%s_%d.npz" % (name, seg_id))
                info = slice_segment(raw, start, end, dict(
                    source_file=npz_name, source_dir=name,
                    collection_group=int(subject), action=action,
                    repetition=seg_id, segmentation="countdown_windows",
                    countdown_start_sec=cnt_from, countdown_end_sec=cnt_to,
                ), dst)
                if info is None:
                    os.remove(dst)
                    rows.append(dict(source_dir=name, subject=subject, action=action,
                                     repetition=seg_id, status="too_few_frames_skipped",
                                     output="", source_file=npz_name, frames=0,
                                     duration_sec=0.0))
                    print("%-22s 段%d 帧数不足, 跳过" % (name, seg_id))
                    continue
                rows.append(dict(source_dir=name, subject=subject, action=action,
                                 repetition=seg_id, status="split_segment",
                                 output=os.path.relpath(dst, OUT).replace("\\", "/"),
                                 source_file=npz_name, frames=info["frames"],
                                 duration_sec=round(info["duration_sec"], 3)))
                print("%-22s 段%d %6.2f-%6.2fs  %4d 帧 -> %s"
                      % (name, seg_id, info["start_sec"], info["end_sec"],
                         info["frames"], os.path.basename(dst)))

    with open(os.path.join(OUT, "manifest.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_dir", "subject", "action", "repetition",
                                          "status", "output", "source_file",
                                          "frames", "duration_sec"])
        w.writeheader()
        w.writerows(rows)
    print("\n合计 %d 条记录 -> %s" % (len(rows), OUT))


if __name__ == "__main__":
    main()
