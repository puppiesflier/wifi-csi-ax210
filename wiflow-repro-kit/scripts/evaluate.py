"""Evaluate a WiFlow checkpoint on the seed-42 test split, with a mean-pose baseline.

Usage:
  python evaluate.py --data-dir DIR --checkpoint X.pth [--subset clean|full] [--max-batches N]

Reports PCK@{10,20,30,40,50} and MPJPE for both the model and the
constant mean-pose baseline (the baseline every PCK number must be reported
alongside -- see the project notes).
"""
import argparse, json, os, random, sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# layout: <root>/wiflow-demo/_tools/evaluate.py -> <root>/wiflow-repro/repo
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "wiflow-repro", "repo")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--subset", choices=["full", "clean"], default="full")
    p.add_argument("--max-batches", type=int, default=0, help="0 = all")
    p.add_argument("--out", default="")
    return p.parse_args()


def main():
    a = parse_args()
    sys.path.insert(0, REPO)

    # mmap the 15 GB array instead of loading it
    _load = np.load
    def _mmap(p, *ar, **kw):
        if isinstance(p, str) and p.endswith(".npy") and os.path.getsize(p) > 1 << 30 and "mmap_mode" not in kw:
            kw["mmap_mode"] = "r"
        return _load(p, *ar, **kw)
    np.load = _mmap

    from dataset import PreprocessedCSIKeypointsDataset, create_preprocessed_train_val_test_loaders
    from models.pose_model import WiFlowPoseModel
    from utils.metrics import calculate_pck, calculate_mpjpe

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ds = PreprocessedCSIKeypointsDataset(data_dir=a.data_dir, keypoint_scale=1000.0,
                                         enable_temporal_clean=True)
    _, _, test_loader = create_preprocessed_train_val_test_loaders(
        dataset=ds, batch_size=a.batch_size, num_workers=0, random_seed=42)

    test_idx = list(test_loader.dataset.indices)
    if a.subset == "clean":
        w2f = ds.window_to_file
        keep = [i for i in test_idx if w2f[i] < 487]
        print(f"clean subset: {len(keep)}/{len(test_idx)} windows")
        loader = DataLoader(Subset(ds, keep), batch_size=a.batch_size, shuffle=False)
    else:
        loader = DataLoader(test_loader.dataset, batch_size=a.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WiFlowPoseModel(dropout=0.5).to(device)
    state = torch.load(a.checkpoint, map_location=device, weights_only=True)
    renames = {"att.": "attention.", "final_conv.": "decoder."}
    state = {next((new + k[len(old):] for old, new in renames.items() if k.startswith(old)), k): v
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"loaded {a.checkpoint}  ({sum(p.numel() for p in model.parameters())/1e6:.3f}M params)")

    def blank():
        return {"samples": 0, "mpjpe": 0.0, "pck@10": 0.0, "pck@20": 0.0,
                "pck@30": 0.0, "pck@40": 0.0, "pck@50": 0.0}

    res = {"model": blank(), "mean_pose": blank()}
    all_true = []
    with torch.no_grad():
        for bi, (bx, by) in enumerate(loader):
            if a.max_batches and bi >= a.max_batches:
                break
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            n = by.size(0)
            all_true.append(by.cpu())
            for k, v in (("model", out),):
                r = res[k]
                r["samples"] += n
                r["mpjpe"] += calculate_mpjpe(v, by) * n
                for t, p in calculate_pck(v, by, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5]).items():
                    r[f"pck@{int(t*100)}"] += p * n
            print(f"  batch {bi+1}: pck20={calculate_pck(out, by, [0.2])[0.2]:.4f}", flush=True)

    true_all = torch.cat(all_true)
    mean_pose = true_all.mean(0, keepdim=True).expand_as(true_all)
    r = res["mean_pose"]
    r["samples"] = len(true_all)
    r["mpjpe"] = calculate_mpjpe(mean_pose, true_all)
    for t, p in calculate_pck(mean_pose, true_all, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5]).items():
        r[f"pck@{int(t*100)}"] = p

    # the model's totals were accumulated as (metric * batch_size); divide once.
    # mean_pose values above were computed directly (no scaling), so leave them.
    mr = res["model"]
    n = mr["samples"] or 1
    for key in list(mr):
        if key != "samples":
            mr[key] /= n
    print(json.dumps(res, indent=2))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
