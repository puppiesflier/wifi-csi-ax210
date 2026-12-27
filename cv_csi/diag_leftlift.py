"""离线诊断 (numpy-only): left_lift 活跃概率塌缩的原因 (CSI 能量/骨架/模板距离)."""
import os
import os.path as osp

import numpy as np

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'


def canon(y, vis):
    mask = (vis >= 0.5) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)
    torso = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (torso > .05)
    scale = np.where(anchors, .218 / np.maximum(torso, .05), 1.0).astype('float32')
    norm = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return norm, mask & anchors[:, None]


def load_all():
    out = []
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.npz'):
                continue
            z = np.load(osp.join(d, fn), allow_pickle=True)
            kps, _ = canon(np.asarray(z['kps'], dtype='float32'),
                           np.asarray(z['vis'], dtype='float32'))
            csi = np.asarray(z['csi'], dtype='float32')
            out.append(dict(file=fn, action=act, subject=int(fn[0]), kps=kps, csi=csi))
    return out


def build_ref(recs):
    by = {}
    for r in recs:
        if r['action'] == 'stand':
            by.setdefault(r['subject'], []).append(r['kps'])
    return {sj: np.median(np.concatenate(v, 0), axis=0).astype('float32')
            for sj, v in by.items()}


def core_mask(kps, ref, action):
    d = np.linalg.norm(kps - ref, axis=-1).max(1)
    if action == 'stand':
        return np.zeros(len(kps), dtype=bool)
    if action == 'lie':
        hs = np.abs(kps[:, 11, 0] - kps[:, 0, 0]) + np.abs(kps[:, 12, 0] - kps[:, 0, 0])
        return (hs > 0.25) & (d > 0.25)
    return d > max(0.2 * 0.218, 0.4 * float(d.max()))


def main():
    recs = load_all()
    REF = build_ref(recs)
    # 打印 left_lift / right_lift / both_lift 文件统计
    for r in recs:
        if r['action'] not in ('left_lift', 'right_lift', 'both_lift', 'squat', 'bend'):
            continue
        kps = r['kps']; ref = REF[r['subject']]
        cm = core_mask(kps, ref, r['action'])
        d = np.linalg.norm(kps - ref, axis=-1).max(1)
        amp = np.abs(r['csi'])
        e = np.abs(np.diff(amp, axis=0)).mean(1)
        e = np.concatenate([[e[0]], e])
        print('%-26s s%d act=%-12s T=%3d core=%.2f d(core)=%.2f d(rest)=%.2f e(core)=%.4f e(rest)=%.4f ratio=%.2f' % (
            r['file'], r['subject'], r['action'], len(kps), cm.mean(),
            d[cm].mean() if cm.any() else np.nan,
            d[~cm].mean() if (~cm).any() else np.nan,
            e[cm].mean() if cm.any() else np.nan,
            e[~cm].mean() if (~cm).any() else np.nan,
            (e[cm].mean() / max(e[~cm].mean(), 1e-9)) if cm.any() else np.nan))
    # 测试集 left_lift 文件的模板匹配 (每帧与各动作核心模板距离)
    print('\n== test left_lift 文件最近模板 ==')
    tpl = {}
    for sj in (1, 2, 3):
        for act in sorted(set(r['action'] for r in recs if r['subject'] == sj)):
            ks = []
            for r in recs:
                if r['subject'] != sj or r['action'] != act or r['file'].endswith('_3.npz'):
                    continue  # 粗略留出 instance3
                if act == 'stand':
                    ks.append(r['kps'].mean(0)); continue
                cm = core_mask(r['kps'], REF[sj], act)
                if cm.sum() >= 5:
                    ks.append(r['kps'][cm].mean(0))
            if ks:
                tpl[(sj, act)] = np.stack(ks).mean(0)
    for r in recs:
        if r['action'] != 'left_lift' or not r['file'].endswith('_3.npz'):
            continue
        sj = r['subject']; cm = core_mask(r['kps'], REF[sj], 'left_lift')
        pm = r['kps'][cm].mean(0) if cm.any() else r['kps'].mean(0)
        ds = []
        for (s2, act), T in tpl.items():
            if s2 != sj:
                continue
            ds.append((np.linalg.norm(pm - T, axis=-1).mean(), act))
        ds.sort()
        print(r['file'], 'top5:', ['%s:%.3f' % (a, dd) for dd, a in ds[:5]])


if __name__ == '__main__':
    main()
