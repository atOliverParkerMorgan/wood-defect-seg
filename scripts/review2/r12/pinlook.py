"""Show a tool's picked voxels (yellow) on CT | labels, cross-sections: python pinlook.py DIR CASE z1,z2.. [x0:x1,y0:y1]"""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from look import ct_of, LUT, R12, OUT
d, c, zs = Path(sys.argv[1]), sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
crop = sys.argv[4] if len(sys.argv) > 4 else None
lab = nib.load(str(R12 / "after" / f"{c}.nii.gz")).dataobj
ct = ct_of(c)
e = np.load(d / f"{c}.npz")
fig, ax = plt.subplots(len(zs), 2, figsize=(12, 6 * len(zs)), squeeze=False)
for r, z in enumerate(zs):
    L = np.asarray(lab[:, :, z]).astype(np.uint8); C = np.asarray(ct[:, :, z])
    P = np.zeros(L.shape, bool); q = e["z"] == z; P[e["x"][q], e["y"][q]] = True
    if crop:
        (a0, a1), (b0, b1) = [tuple(map(int, s.split(":"))) for s in crop.split(",")]
    else:
        a0, a1, b0, b1 = 0, L.shape[0], 0, L.shape[1]
    sl = (slice(a0, a1), slice(b0, b1))
    for k in (0, 1):
        ax[r, k].imshow(C[sl], cmap="gray", vmin=-1000, vmax=0)
    rgba = LUT[L[sl]].copy(); rgba[P[sl]] = (1, 1, 0, 1)
    ax[r, 1].imshow(rgba); ax[r, 0].set_title(f"{c} z{z} CT"); ax[r, 1].set_title(f"labels, picked = yellow ({P.sum()} vox)")
    for a in ax[r]: a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
o = OUT / f"{c}_{d.name}_{zs[0]}_{zs[-1]}.png"; plt.savefig(o, dpi=70); print(o)
