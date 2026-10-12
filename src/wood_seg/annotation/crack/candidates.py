"""Possible missed cracks: dark structures no label covers, for the review page.

A thin crack nobody labelled has no seed band to say where it runs, and oak's earlywood rings are as dark
as it is. A crack crosses the rings; a ring runs along itself. So a candidate line must be a darkness maximum
along the local ring direction (from the CT's own texture, so an off-centre pith or rings bent round a knot
do not matter). Ring shakes run along the rings and are left to the gap test (half air).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import darkness, local_wood, slab_mean
from wood_seg.annotation.crack.redraw import STRUCT26, Params, _CROSS, _inplane, _sl

EXCLUDE_LABELS = (2, 3, 5, 6, 7)
BARK_ZONE_MM = 4.0
GROUP_VOX = 2           # pieces this close in-plane are one candidate
MIN_ACROSS_MM = 5.0     # a crack is a sheet: a dark tube along the log (pith, vessel, gallery) is not


def ring_tangent(s: np.ndarray, sp: Sequence[float], sigma_mm: float = 6.0):
    """Unit direction along the growth rings at each pixel of one slice (row, col components), from the structure
    tensor of the darkness: the rings are the dominant texture, their gradient points across them. None where
    the texture has no direction."""
    f = ndi.gaussian_filter(np.where(np.isfinite(s), s, 0.0).astype(np.float32), 1.0)
    gy, gx = ndi.sobel(f, axis=0), ndi.sobel(f, axis=1)
    sig = [sigma_mm / sp[0], sigma_mm / sp[1]]
    jyy, jxx, jxy = (ndi.gaussian_filter(g, sig) for g in (gy * gy, gx * gx, gx * gy))
    phi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)          # across the rings
    return np.cos(phi), -np.sin(phi), (jxx + jyy) > 1e-6


def radial_lines(d: np.ndarray, axis: int, centre: np.ndarray, d_min: float, contrast: float = 0.15,
                 sp: Sequence[float] = (1.0, 1.0)) -> np.ndarray:
    """Voxels at least *d_min* dark and at least *contrast* darker than the darker of the voxels 2 and 3 voxels
    away along the growth rings, on both sides. A ring runs along itself, so its own wobble (noise, staircase
    pixels) never reaches the contrast, whatever the pith's position; a crack crossing the rings does. Where the
    rings give no direction, the tangent around the slice centre (*centre*: (n_slices, 2) voxels) stands in."""
    v = np.moveaxis(np.asarray(d, np.float32), axis, 0)
    nz, h, w = v.shape
    rr, cc = np.indices((h, w))
    out = np.zeros(v.shape, bool)
    for z in range(nz):
        if not np.all(np.isfinite(centre[z])):
            continue
        s = v[z]
        ty, tx, ok_t = ring_tangent(s, sp)
        ry, rx = rr - centre[z][0], cc - centre[z][1]
        n = np.hypot(ry, rx) + 1e-6
        ty = np.where(ok_t, ty, -rx / n)
        tx = np.where(ok_t, tx, ry / n)
        nb_max = np.full(s.shape, -np.inf, np.float32)
        for k in (2, 3):
            for sgn in (1, -1):
                nb = ndi.map_coordinates(s, [rr + sgn * k * ty, cc + sgn * k * tx], order=1, mode="nearest")
                nb_max = np.maximum(nb_max, nb)
        out[z] = (s >= d_min) & (s - nb_max >= contrast)
    return np.moveaxis(out, 0, axis)


def misses(ct: np.ndarray, labels: np.ndarray, layer, envelope: np.ndarray, material: np.ndarray, zooms: Sequence[float],
           axis: int, air: float, centre: np.ndarray, p: Params = Params(), d_line: float = 0.2, top: int = 3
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
        line = radial_lines(d5, axis, centre[lo:hi], d_line, sp=[zooms[i] for i in range(3) if i != axis])
        found[_sl(axis, a, b)] = (gap | line)[keep]
        dark_sum[_sl(axis, a, b)] = d5[keep]
    excluded = ndi.binary_dilation(np.isin(labels, EXCLUDE_LABELS), _inplane(axis, _CROSS), iterations=2)
    if layer is not None:
        inpl = min(z for i, z in enumerate(zooms) if i != axis)
        excluded |= ndi.binary_dilation(layer == BARK, _inplane(axis, _CROSS),
                                        iterations=max(int(np.ceil(BARK_ZONE_MM / inpl)), 1))
    found &= envelope & ~excluded
    # rings cut a crack into pieces where it crosses a dark band: pieces within GROUP_VOX in-plane are one candidate
    grouped = ndi.binary_dilation(found, _inplane(axis, _CROSS), iterations=GROUP_VOX)
    lab, k = ndi.label(grouped, STRUCT26)
    lab[~found] = 0
    keep = np.zeros(k + 1, bool)
    inpl_axes = [i for i in range(3) if i != axis]
    n_ax = found.shape[axis]
    vox = float(np.prod(zooms))
    size = np.bincount(lab.ravel(), minlength=k + 1)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        a, b = sl[axis].start, sl[axis].stop
        long_enough = (b - a) * zooms[axis] >= p.min_along_mm or a == 0 or b == n_ax
        wide = max((sl[j].stop - sl[j].start) * zooms[j] for j in inpl_axes) >= MIN_ACROSS_MM
        keep[i] = long_enough and wide and size[i] * vox >= p.speck_mm3
    lab[~keep[lab]] = 0
    found = lab > 0
    rows = []
    if k:
        idx = np.arange(1, k + 1)
        mean_dark = ndi.mean(dark_sum, lab, idx)
        size = size[1:]
        cents = ndi.center_of_mass(found, lab, idx)
        for i, s in enumerate(ndi.find_objects(lab), start=1):
            if s is None or not keep[i]:
                continue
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
