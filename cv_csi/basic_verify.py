"""基本技术验证 (不花钱/不采购):
  A. 推理时延: 单窗(20帧=1s)特征+前向耗时, 对照 20fps 预算 50ms/窗
  B. 自校准部署流程: 开机站定几秒取 stand 输出作原点, E1/E2/E3/E4 是否稳定
  C. 可复现性: 固定权重复测 -> 与 metrics.json 一致; 同 seed 初始化/训练步逐位一致

用法: python basic_verify.py
输出: results/basic_verify.json
"""
import json
import os
import os.path as osp
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, r'D:\WiFi-CSI\cv_csi')
import train_wiflow_pose_ax210 as T      # noqa: E402
import make_video_ax210 as V             # noqa: E402

NEW = r'D:\WiFi-CSI\cv_csi\new_tata'
RES = r'D:\WiFi-CSI\results\wiflow_ax210_new_dual_ampdiff'
OUT = r'D:\WiFi-CSI\results\basic_verify.json'


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(42)
    out = dict(device=platform.processor() or platform.machine(),
               torch=torch.__version__, threads=torch.get_num_threads())

    model, prep, info, ck = V.load_model(RES)
    model.eval()
    print("模型: %s  dual=%s arch=%s best_ep=%s"
          % (osp.basename(RES), info['dual'], info['arch'], ck.get('best_epoch')))

    records = T.load_records(NEW)
    train_recs, val_recs, test_recs = T.split_cross_subject(records)
    ref_poses = T.standing_ref_poses(records)
    ds = T.SeqDataset(test_recs, prep, stride=5, dual=info['dual'])
    ds.attach(prep)
    print("test 窗口 (stride=5): %d" % len(ds))

    # ---------------- A. 推理时延 ----------------
    print("\n=== A. 推理时延 (CPU, batch=1) ===")
    s0 = ds[0]
    xa = s0[0].unsqueeze(0)
    xd = s0[1].unsqueeze(0) if info['dual'] else None
    with torch.no_grad():
        for _ in range(5):
            _ = model(xa, xd) if info['dual'] else model(xa)
        n = 100
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            _ = model(xa, xd) if info['dual'] else model(xa)
            lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    # 取特征 (滑窗归一化/转置) 的耗时, 用于估算端到端每窗成本
    with torch.no_grad():
        t0 = time.perf_counter()
        for i in range(n):
            _ = ds[i % len(ds)]
        item_ms = (time.perf_counter() - t0) * 1000 / n
    lat_s = dict(mean=float(lat.mean()), median=float(np.median(lat)),
                 p90=float(np.percentile(lat, 90)),
                 p99=float(np.percentile(lat, 99)),
                 max=float(lat.max()), n=int(n), feature_item_ms=float(item_ms),
                 total_est_ms=float(np.median(lat) + item_ms),
                 budget_ms_20fps=50.0)
    lat_s['realtime_ok'] = bool(lat_s['total_est_ms'] <= 50.0)
    out['latency_ms'] = lat_s
    print("  模型前向: mean %.2f  median %.2f  p90 %.2f  p99 %.2f ms"
          % (lat_s['mean'], lat_s['median'], lat_s['p90'], lat_s['p99']))
    print("  特征构窗: %.2f ms/窗  → 端到端估计 %.2f ms/窗 (20fps 预算 50ms)"
          % (item_ms, lat_s['total_est_ms']))
    print("  实时可行 (<=50ms): %s" % lat_s['realtime_ok'])

    # ---------------- 复测 test 指标 ----------------
    print("\n=== C. 复现: 固定权重复测 ===")
    pred, y, mask = T.predict(model, ds, dual=info['dual'])
    ms = T.metric_summary(pred, y, mask)
    subj_arr = np.array([ds.records[ri]['subject'] for ri, _, _ in ds.samples])
    act_arr = np.array([ds.records[ri]['action'] for ri, _, _ in ds.samples])
    src_arr = np.array([ds.records[ri]['file'] for ri, _, _ in ds.samples])
    with open(osp.join(RES, 'metrics.json'), encoding='utf-8') as f:
        mj = json.load(f)
    rec = mj['test_overall']
    diff_pck = abs(ms['pck20'] - rec['pck20'])
    diff_mpjpe = abs(ms['mpjpe'] - rec['mpjpe'])
    repro_eval = dict(pck20=float(ms['pck20']), pck20_metrics_json=float(rec['pck20']),
                      abs_diff_pck20=float(diff_pck),
                      mpjpe=float(ms['mpjpe']),
                      mpjpe_metrics_json=float(rec['mpjpe']),
                      abs_diff_mpjpe=float(diff_mpjpe),
                      identical=bool(diff_pck < 1e-9 and diff_mpjpe < 1e-9))
    out['repro_eval'] = repro_eval
    print("  PCK@20 %.6f (metrics.json %.6f)  diff %.2e"
          % (ms['pck20'], rec['pck20'], diff_pck))
    print("  MPJPE  %.6f (metrics.json %.6f)  diff %.2e"
          % (ms['mpjpe'], rec['mpjpe'], diff_mpjpe))
    print("  与记录一致: %s" % repro_eval['identical'])

    # ---------------- B. 自校准部署流程 ----------------
    print("\n=== B. 自校准部署: 开机站定几秒取原点 ===")
    cal_all = T.self_calib_ref(pred, subj_arr, act_arr)
    # 用样本的时间信息找"受试者3 的 stand 文件前 N 秒"
    stand_files = sorted(set(r['file'] for r in test_recs if r['action'] == 'stand'))
    print("  stand 文件: %s" % stand_files)

    def cal_from_stand(max_sec=None, only_file=None):
        """模拟部署: 只用站立前 max_sec 秒 (可选限定某个 stand 文件) 的窗口均值。"""
        vals = []
        for i, (ri, st, en) in enumerate(ds.samples):
            r = ds.records[ri]
            if r['action'] != 'stand' or int(r['subject']) != 3:
                continue
            if only_file is not None and r['file'] != only_file:
                continue
            if max_sec is not None:
                if float(r['ts'][en] - r['ts'][0]) > max_sec:
                    continue
            vals.append(pred[i])
        if not vals:
            return None
        return {3: np.stack(vals).mean(0)}

    # 找 subject3 的 stand 文件在 samples 里的 ts 跨度
    cal_variants = {
        'all_stand_windows (当前口径)': cal_all,
        'stand_前3秒': cal_from_stand(max_sec=3.0),
        'stand_前5秒': cal_from_stand(max_sec=5.0),
        '单个stand文件(3stand_1)全量': cal_from_stand(only_file='3stand_1.npz'),
    }
    rows = {}
    base = T.excursion_metrics(pred, y, mask, ref_poses, subj_arr,
                               action_labels=act_arr)
    rows['无自校准(真值站姿作原点)'] = base
    for name, cal in cal_variants.items():
        if cal is None:
            rows[name] = {}
            continue
        e = T.excursion_metrics(pred, y, mask, ref_poses, subj_arr,
                                action_labels=act_arr, calib_ref=cal)
        rows[name] = e
    for name, e in rows.items():
        if not e:
            print("  %-28s (无数据)" % name)
            continue
        print("  %-28s E1 %.3f  E2 %.3f  E3 %.3f  E4 %.3f"
              % (name, e.get('amp_ratio', float('nan')),
                 e.get('dir_cos', float('nan')),
                 e.get('pck20_active', float('nan')),
                 e.get('auroc', float('nan'))))
    out['self_calib'] = rows

    # ---------------- C2. 同 seed 可复现 (初始化 + 3 步训练) ----------------
    print("\n=== C2. 可复现: 同 seed 初始化 + 3 步训练 ===")

    def one_run():
        T.seed_all(42)
        m = T.DualBranchPoseModel(
            dropout=0.0, residual=True, mean_pose=prep['mean_pose'],
            in_dim=int(np.asarray(prep['csi_mean']).shape[0]),
            diff_dim=int(np.asarray(prep['prep_diff']['csi_mean']).shape[0]),
            with_motion_head=False, arch='native')
        m.load_official(T.PRETRAINED)
        sd0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
        sub_ds = T.SeqDataset(train_recs[:3], prep, stride=5, dual=True)
        sub_ds.attach(prep)
        gen = torch.Generator().manual_seed(123)
        loader = DataLoader(sub_ds, batch_size=32, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        m.train()
        losses = []
        for k, (xa_, xd_, y_, mk_, _) in enumerate(loader):
            if k >= 3:
                break
            p = m(xa_, xd_)
            loss = T.masked_loss(p, y_, mk_)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        return sd0, losses, m

    sd1, l1, m1 = one_run()
    sd2, l2, m2 = one_run()
    init_diff = max(float((sd1[k] - sd2[k]).abs().max()) for k in sd1)
    after_diff = max(float((m1.state_dict()[k] - m2.state_dict()[k]).abs().max())
                     for k in sd1)
    repro_train = dict(losses_run1=l1, losses_run2=l2,
                       init_max_abs_diff=init_diff,
                       after3steps_max_abs_diff=after_diff,
                       deterministic=bool(init_diff == 0.0 and after_diff == 0.0
                                          and l1 == l2))
    out['repro_train'] = repro_train
    print("  初始化 max|Δ| = %.3e ; 3 步后 max|Δ| = %.3e ; losses: %s / %s"
          % (init_diff, after_diff, l1, l2))
    print("  训练步确定性: %s" % repro_train['deterministic'])

    os.makedirs(osp.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print("\n结果 -> %s" % OUT)


if __name__ == '__main__':
    main()
