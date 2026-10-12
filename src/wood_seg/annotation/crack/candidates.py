"""Possible missed cracks: dark structures no label covers, for the review page.

A thin crack nobody labelled has no seed band to say where it runs, and oak's earlywood rings are as dark
as it is. Most cracks are radial, and a ring runs along the tangent, so a radial crack is a darkness
maximum along the tangent and a ring never is. Ring shakes are left to the gap test (half air).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import darkness, local_wood, slab_mean
from wood_seg.annotation.crack.redraw import STRUCT26, Params, _CROSS, _inplane, _sl, size_rules

EXCLUDE_LABELS = (2, 3, 5, 6, 7)
BARK_ZONE_MM = 4.0


def radial_lines(d: np.ndarray, axis: int, centre: np.ndarray, d_min: float, reach: int = 2) -> np.ndarray:
    """Voxels at least *d_min* dark that no voxel up to *reach* voxels away along the tangent beats, darker than
    at least one direct neighbour on it. *centre*: (n_slices, 2) log centre per slice, in voxels."""
    v = np.moveaxis(np.asarray(d, np.float32), axis, 0)
    nz, h, w = v.shape
    rr, cc = np.indices((h, w))
    out = np.zeros(v.shape, bool)
    for z in range(nz):
        if not np.all(np.isfinite(centre[z])):
            continue
        ry, rx = rr - centre[z][0], cc - centre[z][1]
        n = np.hypot(ry, rx) + 1e-6
        ty, tx = -rx / n, ry / n                           # unit tangent
        s = v[z]
        ok = s >= d_min
        strict = np.zeros(s.shape, bool)
        for k in range(1, reach + 1):
            for sgn in (1, -1):
                r = np.clip(np.rint(rr + sgn * k * ty).astype(np.int32), 0, h - 1)
                c = np.clip(np.rint(cc + sgn * k * tx).astype(np.int32), 0, w - 1)
                nb = s[r, c]
                ok &= s >= nb
                if k == 1:
                    strict |= s > nb
        out[z] = ok & strict
    return np.moveaxis(out, 0, axis)


def misses(ct: np.ndarray, labels: np.ndarray, layer, envelope: np.ndarray, material: np.ndarray, zooms: Sequence[float],
           axis: int, air: float, centre: np.ndarray, p: Params = Params(), d_line: float = 0.3, top: int = 3
           ) -> Tuple[np.ndarray, List[dict]]:
    """The *top* candidates (numbered 1..top in the returned uint8 volume) and one row each."""
    from wood_seg.annotation.bark.layer import BARK

    n = ct.shape[axis]
    halo = max(p.line_slices, int(np.ceil(6.0 / zooms[axis]))) + 1
    found = np.zeros(ct.shape, bool)
    dark_sum = np.zeros(ct.shape, np.float32)
    for a in range(0, n, p.chunk):
        b = min(a + p.chunk, n)
        lo, hi = max(a - halo, 0), min(b + halo, n)
        sub = np.asarray(ct[_sl(axis, lo, hi)], np.float32)
        d = darkness(sub, local_wood(sub, np.asarray(material[_sl(axis, lo, hi)]), zooms, axis, air), air)
        keep = _sl(axis, a - lo, b - lo)
        gap = slab_mean(d, axis, p.gap_slices) >= p.d_gap
        d5 = slab_mean(d, axis, p.line_slices)
        line = radial_lines(d5, axis, centre[lo:hi], d_line)
        found[_sl(axis, a, b)] = (gap | line)[keep]
        dark_sum[_sl(axis, a, b)] = d5[keep]
    excluded = ndi.binary_dilation(np.isin(labels, EXCLUDE_LABELS), _inplane(axis, _CROSS), iterations=2)
    if layer is not None:
        inpl = min(z for i, z in enumerate(zooms) if i != axis)
        excluded |= ndi.binary_dilation(layer == BARK, _inplane(axis, _CROSS),
                                        iterations=max(int(np.ceil(BARK_ZONE_MM / inpl)), 1))
    found &= envelope & ~excluded
    found = size_rules(found, zooms, axis, p)
    lab, k = ndi.label(found, STRUCT26)
    rows = []
    if k:
        idx = np.arange(1, k + 1)
        mean_dark = ndi.mean(dark_sum, lab, idx)
        size = np.bincount(lab.ravel(), minlength=k + 1)[1:]
        cents = ndi.center_of_mass(found, lab, idx)
        vox = float(np.prod(zooms))
        inpl_axes = [i for i in range(3) if i != axis]
        for i, s in enumerate(ndi.find_objects(lab), start=1):
            ext = [(q.stop - q.start) * z for q, z in zip(s, zooms)]
            rows.append({"k": i, "mm3": round(float(size[i - 1] * vox), 1), "along_mm": round(ext[axis], 1),
                         "cross_mm": round(max(ext[j] for j in inpl_axes), 1),
                         "c": [round(float(x), 1) for x in cents[i - 1]], "mean_dark": round(float(mean_dark[i - 1]), 3),
                         "score": round(ext[axis] * float(mean_dark[i - 1]), 2)})
    rows.sort(key=lambda r: -r["score"])
    rows = rows[:top]
    cand = np.zeros(ct.shape, np.uint8)
    for j, r in enumerate(rows, start=1):
        cand[lab == r["k"]] = j
        r["id"] = j
    return cand, rows
