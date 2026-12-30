"""Round 12 pass 3 (A4): DUB_36's knot under the rot cavity has a rectangular unlabelled window at z~905-925 (straight
edges along z, the CT spindle continues). Wood voxels between knot runs of the same (x, y) column, gap <= 45 slices,
within z880-950, CT above the knot's median - 200 HU, become Knot. Writes OUT/DUB_36.npz (x, y, z, to, was).
python knotgap36.py OUT_DIR   (laptop: r12/after, r12/npy)"""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
R12 = Path.home() / "wood-defect-seg/data/annotation/r12"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
Z0, Z1 = 880, 951
lab = np.asarray(nib.load(str(R12 / "after/DUB_36.nii.gz")).dataobj[:, :, Z0:Z1]).astype(np.uint8)
ct = np.asarray(np.load(R12 / "npy/DUB_36_ct.npy", mmap_mode="r")[:, :, Z0:Z1])
K = lab == 2
kmed = np.median(ct[K])
new = np.zeros_like(K)
xs, ys = np.nonzero(K.any(axis=2))
for x, y in zip(xs, ys):
    kz = np.flatnonzero(K[x, y])
    for a, b in zip(kz[:-1], kz[1:]):
        if 1 < b - a <= 45:
            seg = slice(a + 1, b)
            m = (lab[x, y, seg] == 1) & (ct[x, y, seg] > kmed - 200)
            new[x, y, seg] |= m
w = np.nonzero(new)
print("knot median CT", kmed, "filled", new.sum(), "z", (w[2] + Z0).min() if new.any() else None, (w[2] + Z0).max() if new.any() else None)
np.savez_compressed(out / "DUB_36.npz", x=w[0], y=w[1], z=w[2] + Z0, to=np.full(len(w[0]), 2, np.uint8), was=np.full(len(w[0]), 1, np.uint8))
