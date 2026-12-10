"""Crops where a new gold removed the old gold's bark: CT, hand, old gold, new gold, a model's prediction.

python scripts/review2/gold_removed_crops.py PRED_DIR OLD_DIR NEW_DIR OUT.npz CASE:FRACTION:SEEN ...   (repo root)

SEEN 1: removed bark where the model has bark within R voxels; 0: where it has none. N points evenly around the log
on the cross-section at FRACTION of the log's length. Keys <case>-<seen>_<k>_{ct,hand,old,new,pred}.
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


def main(pred_dir, old_dir, new_dir, out, specs):
    from wood_seg.annotation.volumes import infer_log_axis

    res = {}
    for spec in specs:
        case, frac, seen = spec.split(":")
        old, zooms = load(Path(old_dir) / f"{case}.nii.gz")
        ax = infer_log_axis(old.shape, zooms)
        z = int(float(frac) * (old.shape[ax] - 1))
        vols = {"ct": plane(load(D / "images" / f"{case}_0000.nii.gz", np.float32)[0], ax, z),
                "hand": plane(load(D / "labels" / f"{case}.nii.gz")[0], ax, z), "old": plane(old, ax, z),
                "new": plane(load(Path(new_dir) / f"{case}.nii.gz")[0], ax, z),
                "pred": plane(load(Path(pred_dir) / f"{case}.nii.gz")[0], ax, z)}
        gone = (vols["old"] == 4) & (vols["new"] != 4)
        disk = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R
        near = ndi.binary_dilation(vols["pred"] == 4, disk)
        gone &= near if seen == "1" else ~near
        pts = np.argwhere(gone)
        print(case, "slice", z, "seen", seen, "removed voxels here", len(pts), flush=True)
        if not len(pts):
            continue
        c = np.argwhere(vols["old"] > 0).mean(axis=0)
        ang = np.arctan2(pts[:, 0] - c[0], pts[:, 1] - c[1])
        tag = f"{case}-{seen}"
        for k in range(N):
            t = -np.pi + (k + 0.5) * 2 * np.pi / N
            p = pts[np.argmin(np.abs(np.angle(np.exp(1j * (ang - t)))))]
            for name, v in vols.items():
                res[f"{tag}_{k}_{name}"] = crop(v, int(p[0]), int(p[1]))
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(*sys.argv[1:5], sys.argv[5:])
