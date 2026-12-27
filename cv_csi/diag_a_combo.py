"""离线诊断 (numpy-only): A 组回归预测偏离 dA 与活跃概率融合的 AUROC."""
import os
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
from diag_v7_probs import auroc  # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results'


def canon(y, vis):
    mask = (vis >= 0.5) & np.isfinite(y).all(-1) & np.any(y != 0, axis=-1)
    torso = np.linalg.norm(y[:, 2] - y[:, 12], axis=-1)
    anchors = mask[:, 8] & mask[:, 2] & mask[:, 12] & (torso > .05)
    scale = np.where(anchors, .218 / np.maximum(torso, .05), 1.0).astype('float32')
    norm = (.3 + (y - y[:, 8:9]) * scale[:, None, None]).astype('float32')
    return norm, mask & anchors[:, None]


def build_ref():
    by = {}
    for act in sorted(os.listdir(NEW)):
        d = osp.join(NEW, act)
        if not osp.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.npz'):
                continue
            sj = int(fn[0])
            z = np.load(osp.join(d, fn), allow_pickle=True)
            kps, mask = canon(np.asarray(z['kps'], dtype='float32'),
                              np.asarray(z['vis'], dtype='float32'))
            if act == 'stand':
                by.setdefault(sj, []).append(kps)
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


def smooth_groups(vals, keys, k=5):
    out = np.empty_like(vals)
    d = {}
    for i, key in enumerate(keys):
        d.setdefault(key, []).append(i)
    half = k // 2
    for key, ii in d.items():
        if len(ii) == 1:
            out[ii] = vals[ii]; continue
        x = vals[ii]
        for j, i in enumerate(ii):
            lo = max(0, j - half); hi = min(len(x), j + half + 1)
            out[i] = x[lo:hi].mean()
    return out


def main():
    REF = build_ref()
    for split, apath in (('val', 'preds_val_A_group.npz'),
                         ('test', osp.join('wiflow_ax210_new_file_boneonly', 'preds_test.npz'))):
        a = np.load(osp.join(RES, apath), allow_pickle=True)
        P = a['pred'].astype('float64'); src = [str(s) for s in a['src']]
        fr = a['frame'].astype(int)
        # 真值 core at those frames + dA
        cores = []; acts = []; subj = []
        # 缓存每文件 kps
        for s_, e_ in zip(src, fr):
            sj = int(s_[0]); act = s_[:s_.rfind('_')]
            cores.append(None)
        # 直接用 npz 文件名映射目录
        # 构建 file->(action, core mask) 缓存
        cache = {}
        for zfile in sorted(os.listdir(NEW)):
            d = osp.join(NEW, zfile)
            if not osp.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith('.npz'):
                    continue
                cache[fn] = (zfile, osp.join(d, fn))
        def get_core(fh):
            if fh not in cache:
                return None
            act, path = cache[fh]
            z = np.load(path, allow_pickle=True)
            kps, _ = canon(np.asarray(z['kps'], dtype='float32'),
                           np.asarray(z['vis'], dtype='float32'))
            sj = int(fh[0])
            return act, sj, core_mask(kps, REF[sj], act)
        kpm = {}
        dA = []; core = []; actv = []; sjl = []
        for s_, e_ in zip(src, fr):
            if s_ not in kpm:
                kpm[s_] = get_core(s_)
            act, sj, cm = kpm[s_]
            ref = REF[sj]
            dA.append(np.linalg.norm(P[len(dA)] - ref, axis=-1).max())
            core.append(bool(cm[e_])); actv.append(act); sjl.append(sj)
        dA = np.array(dA); core = np.array(core); actv = np.array(actv)
        # 平滑 dA (同文件每 5 帧)
        keys = [(s_, i // 40) for i, s_ in enumerate(src)]  # dummy keep per file contiguous
        # 采用按文件内的顺序位置平滑
        dAs = np.empty_like(dA)
        for fh in sorted(set(src)):
            ii = np.where(np.array(src) == fh)[0]
            dAs[ii] = smooth_groups(dA[ii], np.zeros(len(ii), int), 5)
        # 读取 v7/v6 的 pa (sel5 对齐)
        pa_map = {}
        for tag in ('v7', 'v6'):
            zz = np.load(osp.join(RES, 'setting1_%s_%s_probs.npz' % (tag, split)), allow_pickle=True)
            dd = {}
            f, e, s = zz['f'], zz['e'], zz['s']
            pa = np.zeros(len(f))
            for sj in (1, 2, 3):
                mk = np.flatnonzero(s == sj)
                pa[mk] = zz['pa_%d' % sj]
            for kk in range(len(f)):
                dd[(str(f[kk]), int(e[kk]))] = pa[kk]
            pa_map[tag] = np.array([dd[(s_, int(e_))] for s_, e_ in zip(src, fr)])
        sel = np.array([e_ % 5 == 4 for e_ in fr])
        print('== %s A n=%d core=%.2f sel5=%d ==' % (split, len(dA), core.mean(), sel.sum()))
        print('  AUROC dA %.4f | dA_smooth %.4f' % (auroc(dA, core), auroc(dAs, core)))
        for tag in ('v6', 'v7'):
            p = pa_map[tag]
            for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
                a1 = np.argsort(p, kind='mergesort'); r1 = np.empty(len(p)); r1[a1] = np.arange(len(p)) / max(len(p) - 1, 1)
                a2 = np.argsort(dAs, kind='mergesort'); r2 = np.empty(len(p)); r2[a2] = np.arange(len(p)) / max(len(p) - 1, 1)
                sc = w * r1 + (1 - w) * r2
                print('  %s pa_rank %.2f + dA_rank %.2f -> AUROC %.4f' % (tag, w, 1 - w, auroc(sc, core)))


if __name__ == '__main__':
    main()
