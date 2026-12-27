"""v10 文件级聚合/窗口级判定 CV (91 文件, 仅 numpy, 读取 v10 action CV 窗口概率)."""
import os.path as osp
import re

import numpy as np

RES = r'D:\WiFi-CSI\results'
CLASSES = sorted(['bend', 'both_lift', 'front_walk', 'left_and_right_walk', 'left_lift',
                  'left_turn', 'lie', 'right_lift', 'right_turn', 'sit', 'squat', 'stand'])


def main():
    z = np.load(osp.join(RES, 'setting1_v10_action_cv_base20.npz'), allow_pickle=True)
    files = [k for k in z.files if not k.endswith('_es')]
    print('files', len(files), 'classes', len(CLASSES))

    def gt(fn):
        # 文件名去掉前缀受试者号、后缀 _1/_2/_3 与 .npz, 再匹配动作名
        name = re.sub(r'^\d', '', fn)
        name = re.sub(r'_?\d?\.npz$', '', name)
        name = re.sub(r'\d$', '', name)
        for c in sorted(CLASSES, key=len, reverse=True):
            if name == c or name.startswith(c):
                return c
        return None

    # 校验 gt 解析
    bad = [f for f in files if gt(f) is None]
    if bad:
        print('UNPARSED', bad[:10]); return
    # 校验文件名 -> 真实动作: 用 npz 外的文件名规则
    accs = {}

    def evaluate(fn_map, label):
        ok = []; per = {}
        for f in files:
            g = gt(f)
            if g == 'stand':
                continue
            p = fn_map(f)
            ok.append(p == g); per.setdefault(g, []).append(p == g)
        acc = float(np.mean(ok))
        accs[label] = acc
        w = {a: float(np.mean(per[a])) for a in ('left_and_right_walk', 'front_walk',
                                                 'left_turn', 'right_turn', 'left_lift',
                                                 'right_lift', 'both_lift', 'lie', 'squat', 'sit')}
        print('%-22s acc %.3f | lr_walk %.2f fwalk %.2f lturn %.2f rturn %.2f llift %.2f rlift %.2f blift %.2f lie %.2f squat %.2f sit %.2f' % (
            label, acc, w['left_and_right_walk'], w['front_walk'], w['left_turn'],
            w['right_turn'], w['left_lift'], w['right_lift'], w['both_lift'], w['lie'],
            w['squat'], w['sit']))

    def P(f):
        return z[f]

    evaluate(lambda f: CLASSES[int(P(f).mean(0).argmax())], 'mean')
    evaluate(lambda f: CLASSES[int(np.log(np.clip(P(f), 1e-9, 1)).mean(0).argmax())], 'logmean')
    evaluate(lambda f: CLASSES[int(np.median(P(f), 0).argmax())], 'median')
    evaluate(lambda f: CLASSES[int(np.argmax(np.bincount(P(f).argmax(1), minlength=12)))], 'vote')
    # top-k 置信度窗口均值
    for k in (5, 10, 20, 40):
        def fn(f, k=k):
            p = P(f); c = p.max(1)
            ii = np.argsort(c)[::-1][:min(k, len(c))]
            return CLASSES[int(p[ii].mean(0).argmax())]
        evaluate(fn, 'top%d_mean' % k)
    # 去低置信度窗口 (max prob > q)
    for q in (0.2, 0.3, 0.4, 0.5):
        def fn(f, q=q):
            p = P(f); m = p.max(1) > q
            if m.sum() == 0:
                m = np.ones(len(p), bool)
            return CLASSES[int(p[m].mean(0).argmax())]
        evaluate(fn, 'conf>%.1f' % q)
    # 窗口级 majority + 文件级均值 融合: 若两者一致用之一
    # 分段: 文件内先按窗口 argmax 平滑取众数
    print('\nbest:', max(accs.items(), key=lambda kv: kv[1]))


if __name__ == '__main__':
    main()
