"""Crops of a gold part around its bark: the CT, the hand labels, the gold (v8) and a model's prediction.

python scripts/review2/gold_crops.py PRED_DIR OUT.npz CASE[:FRACTION[:PATTERN]] ...      (run from the repo root)

For each case, the cross-section at FRACTION of the log's length (default 0.5) and N points evenly around the log on
the gold's bark/wood boundary; per point a (2H x 2H) crop of each volume. PATTERN (three digits: v8, hand, pred) keeps
only boundary points where each of the three has (1) or has not (0) bark within R voxels, e.g. 100 = only the gold.
Saved as <case>_<k>_{ct,hand,v8,pred} plus
<case>_meta (slice index, the point, the axis).
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

D = Path("data/raw")
H = 40
N = 6
R = 8


def load(p, dt=np.uint8):
    img = nib.load(str(p))
    return np.asarray(img.dataobj, dt), tuple(float(z) for z in img.header.get_zooms()[:3])


def plane(a, ax, z):
    return np.asarray(np.moveaxis(a, ax, 2)[:, :, z])


def crop(a, c0, c1):
    out = np.zeros((2 * H, 2 * H), a.dtype)
    s0, s1 = max(c0 - H, 0), max(c1 - H, 0)
    e0, e1 = min(c0 + H, a.shape[0]), min(c1 + H, a.shape[1])
    out[s0 - (c0 - H):e0 - (c0 - H), s1 - (c1 - H):e1 - (c1 - H)] = a[s0:e0, s1:e1]
    return out


def main(pred_dir, out, specs):
    from wood_seg.annotation.volumes import infer_log_axis

    res = {}
    for spec in specs:
        case, frac, pat = (spec.split(":") + ["", ""])[:3]
        v8, zooms = load(D / "labels_final_v8" / f"{case}.nii.gz")
        ax = infer_log_axis(v8.shape, zooms)
        z = int(float(frac or 0.5) * (v8.shape[ax] - 1))
        L = plane(v8, ax, z)
        vols = {"ct": plane(load(D / "images" / f"{case}_0000.nii.gz", np.float32)[0], ax, z),
                "hand": plane(load(D / "labels" / f"{case}.nii.gz")[0], ax, z), "v8": L,
                "pred": plane(load(Path(pred_dir) / f"{case}.nii.gz")[0], ax, z)}
        tag = case + (f"-{pat}" if pat else "")
        edge = (L == 1) & ndi.binary_dilation(L == 4)
        if pat:
            disk = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R
            near = [ndi.binary_dilation(vols[k] == 4, disk) for k in ("hand", "pred")]
            want = [d == "1" for d in pat[1:]]
            for m, w in zip(near, want):
                edge &= m if w else ~m
        pts = np.argwhere(edge)
        if not len(pts):
            print(case, "no bark/wood boundary on slice", z)
            continue
        c = np.argwhere(L > 0).mean(axis=0)
        ang = np.arctan2(pts[:, 0] - c[0], pts[:, 1] - c[1])
        for k in range(N):
            t = -np.pi + (k + 0.5) * 2 * np.pi / N
            p = pts[np.argmin(np.abs(np.angle(np.exp(1j * (ang - t)))))]
            for name, v in vols.items():
                res[f"{tag}_{k}_{name}"] = crop(v, int(p[0]), int(p[1]))
            res[f"{tag}_{k}_meta"] = np.array([z, p[0], p[1], ax])
        print(case, "slice", z, "axis", ax, "pattern", pat or "-", "points", len(pts), flush=True)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
