"""Bark along each cross-section's outline: the share of the closed outline (labels > 0 and not 7, closed over
CLOSE_MM and filled, so open cracks are inside) with Bark within NEAR_MM, per slice. A split section whose split-off
half lost its bark shows as a drop (DUB_18, 2026-12-01). Local, light.

    python outline_bark.py LABELS [LABELS_B] [--z Z0-Z1] [--below 0.85]

With two label files, both columns side by side. Prints the slices below the threshold and the median.
"""
from __future__ import annotations

import argparse

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

CLOSE_MM = 8.0
NEAR_MM = 6.0
BARK = 4


def coverage(L2: np.ndarray, sp: float) -> float | None:
    m = (L2 > 0) & (L2 != 7)
    if m.sum() < 1000:
        return None
    it = max(1, int(round(CLOSE_MM / sp)))
    st = ndi.generate_binary_structure(2, 1)
    solid = ndi.binary_fill_holes(ndi.binary_closing(np.pad(m, it), st, iterations=it)[it:-it, it:-it])
    edge = solid & ~ndi.binary_erosion(solid)
    near = ndi.distance_transform_edt(L2 != BARK) * sp <= NEAR_MM
    return float(near[edge].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--z", default=None)
    ap.add_argument("--below", type=float, default=0.85)
    a = ap.parse_args()
    imgs = [nib.load(p) for p in a.labels]
    vols = [np.asarray(i.dataobj) for i in imgs]
    sp = float(imgs[0].header.get_zooms()[0])
    n = vols[0].shape[2]
    z0, z1 = (int(x) for x in a.z.split("-")) if a.z else (0, n - 1)
    rows = []
    for z in range(z0, z1 + 1):
        c = [coverage(v[:, :, z], sp) for v in vols]
        if None in c:
            continue
        rows.append((z, c))
    low = [(z, [round(x, 2) for x in c]) for z, c in rows if c[-1] < a.below]
    print(f"slices with {a.labels[-1].split('/')[-1]} coverage < {a.below}: {len(low)}")
    print(low)
    print("median per file:", [round(float(np.median([c[k] for _, c in rows])), 3) for k in range(len(vols))])


if __name__ == "__main__":
    main()
