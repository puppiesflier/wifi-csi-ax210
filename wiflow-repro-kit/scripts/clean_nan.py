"""Zero the corrupted windows in csi_windows.npy (in place, mmap).

Criteria (matches RuView's independent audit): a 540x20 window is corrupt if it
contains any non-finite value, OR if max |finite value| > 1.5 (normal data is
normalised to [0,1]).

Usage: python clean_nan.py <data_dir>
"""
import os, sys, time
import numpy as np

data_dir = sys.argv[1] if len(sys.argv) > 1 else "."
path = os.path.join(data_dir, "csi_windows.npy")
csi = np.load(path, mmap_mode="r+")
print(f"{path}: {csi.shape} {csi.dtype}", flush=True)

zeroed = 0
bad_idx = []
CHUNK = 4000
t0 = time.time()
for i in range(0, len(csi), CHUNK):
    block = csi[i:i+CHUNK]
    finite = np.isfinite(block)
    bad = (~finite).any(axis=(1, 2)) | (np.abs(np.where(finite, block, 0)).max(axis=(1, 2)) > 1.5)
    if bad.any():
        where = np.flatnonzero(bad) + i
        bad_idx.append(where)
        block[np.flatnonzero(bad)] = 0.0
        zeroed += int(bad.sum())
    if (i // CHUNK) % 10 == 0:
        print(f"  scanned {i+block.shape[0]:>7}/{len(csi)}  bad so far {zeroed}", flush=True)
csi.flush()
print(f"zeroed {zeroed} corrupted windows in {time.time()-t0:.1f}s", flush=True)
if bad_idx:
    allbad = np.concatenate(bad_idx)
    print(f"index range {allbad.min()}..{allbad.max()}", flush=True)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrupt_windows_mask.npy"),
            np.isin(np.arange(len(csi)), allbad))
    print("mask saved", flush=True)
if zeroed == 0:
    print("NOTE: nothing was corrupt (already cleaned, or a different dataset)", flush=True)
