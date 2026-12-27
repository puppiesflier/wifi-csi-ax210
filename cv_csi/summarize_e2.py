"""E2 结果汇总: baseline / E2-A / E2-B 逐动作 + 总表的 PCK / 自校 E1 / 活跃 PCK。"""
import sys

import numpy as np

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T  # noqa: E402

RUNS = [('base', 'wiflow_ax210_new_dual_ampdiff'),
        ('E2-A', 'wiflow_ax210_new_e2_devjoint'),
        ('E2-B', 'wiflow_ax210_new_e2_delta')]
THR = 0.2 * 0.218


def load(recs):
    ref = T.standing_ref_poses(recs)
    out = {}
    for tag, run in RUNS:
        z = np.load(r'D:\WiFi-CSI\results\%s\preds_test.npz' % run, allow_pickle=True)
        pred, Y, mask = z['pred'], z['Y'], z['mask']
        act, subj = z['action'], z['subject']
        cal = T.self_calib_ref(pred, subj, act)
        out[tag] = (pred, Y, mask, act, subj, cal, ref)
    return out


def stats(pred, Y, mask, subj, cal, ref, sel):
    rf = np.stack([ref[int(x)] for x in subj[sel]])
    c0 = np.stack([cal[int(x)] for x in subj[sel]])
    p, y, mk = pred[sel], Y[sel], mask[sel]
    dP, dT = p - c0, y - rf
    at = np.linalg.norm(dT, axis=-1)
    ap = np.linalg.norm(dP, axis=-1)
    active = (at > THR) & mk
    e1 = float(ap[active].mean() / max(at[active].mean(), 1e-12)) if active.sum() else float('nan')
    pck = float(((np.linalg.norm(p - y, axis=-1) <= THR) & mk).sum() / max(mk.sum(), 1))
    actpck = float(((np.linalg.norm(p - y, axis=-1) <= THR) & active).sum() / max(active.sum(), 1)) if active.sum() else float('nan')
    return pck, e1, actpck, int(active.sum())


def main():
    recs = T.load_records(r'D:\WiFi-CSI\cv_csi\new_tata')
    data = load(recs)
    acts = sorted(set(data['base'][3].tolist()))
    print('%-16s %s' % ('动作', ' | '.join('%-22s' % t for t, _ in RUNS)))
    print('%-16s %s' % ('(PCK/E1/actPCK)', ' | '.join('%-22s' % 'PCK / 自校E1 / 活跃PCK' for _ in RUNS)))
    for a in acts:
        row = []
        for tag, _ in RUNS:
            pred, Y, mask, act, subj, cal, ref = data[tag]
            pck, e1, apck, _ = stats(pred, Y, mask, subj, cal, ref, act == a)
            row.append('%6.3f / %6.3f / %6.3f' % (pck, e1, apck))
        print('%-16s %s' % (a, ' | '.join(row)))
    print('-' * 100)
    row = []
    for tag, _ in RUNS:
        pred, Y, mask, act, subj, cal, ref = data[tag]
        pck, e1, apck, n = stats(pred, Y, mask, subj, cal, ref, np.ones(len(act), bool))
        row.append('%6.3f / %6.3f / %6.3f' % (pck, e1, apck))
    print('%-16s %s' % ('ALL', ' | '.join(row)))


if __name__ == '__main__':
    main()
