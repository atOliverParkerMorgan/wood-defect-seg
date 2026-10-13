"""Possible missed cracks: open air gaps no label covers, for the review page.

Only the gap (at least half air in a 3-slice mean) is proposed. A free search for thin, partly dark cracks was
tried on DUB_14 and DUB_13 (2026-10-12): oak's earlywood bands reach the same darkness (0.25–0.4 on dried logs)
and CT noise gives isolated maxima, so it returned rings, noise and blobs that grew together (about 20
candidates per 24 mm of log). The air audit of all 31 logs found little air inside the wood that no label
covers, so the list is short. Thin unlabelled cracks are not proposed, voids thicker than 6 mm
(heartwood cavities) are left to the rot work, and tunnels along the grain (insect galleries) are not cracks.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import darkness, local_wood, slab_mean
from wood_seg.annotation.crack.redraw import STRUCT26, Params, _CROSS, _inplane, _sl

EXCLUDE_LABELS = (2, 3, 5, 6, 7)
BARK_ZONE_MM = 4.0
MIN_ACROSS_MM = 5.0     # a crack is a sheet: a dark tube along the log (pith, vessel, gallery) is not
MAX_HALF_MM = 3.0       # ... and thin: a void more than 6 mm thick is a cavity (rot work), not a crack
MAX_SD_MIN_MM = 1.2     # ... and planar: spread across its thinnest direction at most this (a pocket is not a sheet)
MIN_SD_MID_MM = 2.0     # ... and wide in two directions: a tunnel along the grain (insect gallery) is not a sheet
SURFACE_FRAC = 0.75     # beyond this share of the radius, a sheet running along the surface is a bark gap
TANGENTIAL_COS = 0.87   # sheet normal within 30 degrees of the radius: it runs along the surface


def misses(ct: np.ndarray, labels: np.ndarray, layer, envelope: np.ndarray, material: np.ndarray, zooms: Sequence[float],
           axis: int, air: float, centre: np.ndarray, p: Params = Params(), top: int = 3) -> Tuple[np.ndarray, List[dict]]:
    """The *top* candidates (numbered 1..top in the returned uint8 volume) and one row each."""
    from wood_seg.annotation.bark.layer import BARK

    n = ct.shape[axis]
    halo = max(p.gap_slices, int(np.ceil(6.0 / zooms[axis]))) + 1
    found = np.zeros(ct.shape, bool)
    dark = np.zeros(ct.shape, np.float32)
    for a in range(0, n, p.chunk):
        b = min(a + p.chunk, n)
        lo, hi = max(a - halo, 0), min(b + halo, n)
        sub = np.asarray(ct[_sl(axis, lo, hi)], np.float32)
        d3 = slab_mean(darkness(sub, local_wood(sub, np.asarray(material[_sl(axis, lo, hi)]), zooms, axis, air), air),
                       axis, p.gap_slices)
        keep = _sl(axis, a - lo, b - lo)
        found[_sl(axis, a, b)] = (d3 >= p.d_gap)[keep]
        dark[_sl(axis, a, b)] = d3[keep]
    excluded = ndi.binary_dilation(np.isin(labels, EXCLUDE_LABELS), _inplane(axis, _CROSS), iterations=2)
    if layer is not None:
        inpl = min(z for i, z in enumerate(zooms) if i != axis)
        excluded |= ndi.binary_dilation(layer == BARK, _inplane(axis, _CROSS),
                                        iterations=max(int(np.ceil(BARK_ZONE_MM / inpl)), 1))
    found &= envelope & ~excluded
    lab, k = ndi.label(found, STRUCT26)
    inpl_axes = [i for i in range(3) if i != axis]
    vox = float(np.prod(zooms))
    size = np.bincount(lab.ravel(), minlength=k + 1)
    rows = []
    sls = ndi.find_objects(lab)
    for i, sl in enumerate(sls, start=1):
        if sl is None:
            continue
        a, b = sl[axis].start, sl[axis].stop
        long_enough = (b - a) * zooms[axis] >= p.min_along_mm or a == 0 or b == n
        across = max((sl[j].stop - sl[j].start) * zooms[j] for j in inpl_axes)
        if not (long_enough and across >= MIN_ACROSS_MM and size[i] * vox >= p.speck_mm3):
            continue
        m = lab[sl] == i
        half = float(ndi.distance_transform_edt(np.pad(m, 1), sampling=zooms).max())
        if half > MAX_HALF_MM:
            continue
        pts = np.argwhere(m) + [q.start for q in sl]
        c = pts.mean(axis=0)
        mm = (pts - c) * np.asarray(zooms, float)
        if len(mm) > 50_000:
            mm = mm[:: len(mm) // 50_000 + 1]
        w, v = np.linalg.eigh(np.cov(mm.T) + 1e-9 * np.eye(3))
        if np.sqrt(max(w[0], 0.0)) > MAX_SD_MIN_MM:
            continue                                         # not planar: a pocket
        if np.sqrt(max(w[1], 0.0)) < MIN_SD_MID_MM:
            continue                                         # narrow in two directions: a tunnel (insect gallery)
        zc = int(np.clip(round(c[axis]), 0, n - 1))
        if np.all(np.isfinite(centre[zc])):
            rad = np.zeros(3)
            rad[inpl_axes[0]], rad[inpl_axes[1]] = (c[inpl_axes] - centre[zc]) * np.asarray(zooms, float)[inpl_axes]
            r_mm = float(np.linalg.norm(rad))
            r_log = float(np.sqrt(envelope[_sl(axis, zc, zc + 1)].sum() * np.prod([zooms[j] for j in inpl_axes]) / np.pi))
            if r_mm >= SURFACE_FRAC * r_log and abs(float(v[:, 0] @ rad)) / max(r_mm, 1e-6) >= TANGENTIAL_COS:
                continue                                     # a sheet along the surface: the gap under bark

        md = float(dark[sl][m].mean())
        ext_along = (b - a) * zooms[axis]
        rows.append({"k": i, "mm3": round(float(size[i] * vox), 1), "along_mm": round(ext_along, 1),
                     "cross_mm": round(across, 1), "c": [round(float(x), 1) for x in c], "mean_dark": round(md, 3),
                     "score": round(float(size[i] * vox), 1)})
    rows.sort(key=lambda r: -r["score"])
    rows = rows[:top]
    cand = np.zeros(ct.shape, np.uint8)
    for j, r in enumerate(rows, start=1):
        sl = sls[r["k"] - 1]
        cand[sl][lab[sl] == r["k"]] = j
        r["id"] = j
    return cand, rows
