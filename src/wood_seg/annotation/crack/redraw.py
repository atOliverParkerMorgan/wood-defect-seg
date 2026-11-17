"""Redraw cracks from the CT: the gap (at least half air) and the centre line of sub-voxel cracks, plus a margin."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import darkness, local_wood, slab_mean

def seed_normal(seeds: np.ndarray, axis: int, zooms: Sequence[float], sigma_mm: Tuple[float, float] = (1.5, 2.0)
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per voxel, the in-plane unit normal of the seed band (row and column components, voxel units) and
    whether it is defined, from the structure tensor of the seed mask."""
    inpl = [i for i in range(3) if i != axis]
    f = ndi.gaussian_filter(np.asarray(seeds, np.float32), [0.0 if i == axis else 1.0 for i in range(3)])
    gy = ndi.sobel(f, axis=inpl[0])
    gx = ndi.sobel(f, axis=inpl[1])
    sig = [sigma_mm[1] / zooms[i] if i == axis else sigma_mm[0] / zooms[i] for i in range(3)]
    jyy = ndi.gaussian_filter(gy * gy, sig)
    jxx = ndi.gaussian_filter(gx * gx, sig)
    jxy = ndi.gaussian_filter(gx * gy, sig)
    phi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)          # direction of strongest change: across the band
    return np.sin(phi).astype(np.float32), np.cos(phi).astype(np.float32), (jxx + jyy) > 1e-4


def centre_line(d: np.ndarray, seeds: np.ndarray, axis: int, zooms: Sequence[float], d_min: float, reach: int = 4,
                within: Optional[np.ndarray] = None) -> np.ndarray:
    """The darkest line along a seed band: voxels at least *d_min* dark that no voxel up to *reach* voxels away
    along the band's normal beats, and darker than at least one direct neighbour on it. Only voxels *within*
    (default: the seed band plus one voxel in-plane) take part, so something darker outside the band cannot
    hide a crack inside it.

    A crack thinner than a voxel never reaches half air; its darkest line is what remains of it. Oak's dark
    earlywood rings are lines too and cross cracks at every angle: along the crack's normal the crack beats
    them, so a crossing ring adds nothing.
    """
    if within is None:
        within = ndi.binary_dilation(np.asarray(seeds, bool), _inplane(axis, _CROSS))
    ny, nx, ok = seed_normal(seeds, axis, zooms)
    v = np.where(within, np.asarray(d, np.float32), -np.inf)
    v = np.moveaxis(v, axis, 0)
    ny, nx, ok = (np.moveaxis(a, axis, 0) for a in (ny, nx, ok))
    nz, h, w = v.shape
    zi, ri, ci = np.indices(v.shape, sparse=True)
    out = ok & (v >= d_min)
    strict = np.zeros(v.shape, bool)
    for k in range(1, reach + 1):
        for sgn in (1, -1):
            r = np.clip(np.rint(ri + sgn * k * ny).astype(np.int32), 0, h - 1)
            c = np.clip(np.rint(ci + sgn * k * nx).astype(np.int32), 0, w - 1)
            nb = v[zi, r, c]
            out &= v >= nb
            if k == 1:
                strict |= (v > nb) & np.isfinite(nb)        # beating a voxel outside the band proves nothing
    return np.moveaxis(out & strict, 0, axis)


STRUCT26 = np.ones((3, 3, 3), bool)


@dataclass
class Params:
    d_gap: float = 0.5               # at least half air: the gap
    d_line: float = 0.15             # centre line of a sub-voxel crack: at least this dark in the 2 mm average
    margin_vox: int = 1              # in-plane margin on each side (the user's choice, 2026-10-11)
    corridor_mm: float = 1.5         # the redraw stays this close to the seeds in-plane (their band holds the crack) ...
    corridor_along_mm: float = 10.0  # ... and this close along the log
    gap_slices: int = 3
    line_slices: int = 5
    min_along_mm: float = 10.0       # a crack continues at least this far along the log ...
    speck_mm3: float = 25.0          # ... and is at least this big
    chunk: int = 64                  # slices per chunk when computing darkness


def _sl(axis: int, a: int, b: int) -> tuple:
    idx = [slice(None)] * 3
    idx[axis] = slice(a, b)
    return tuple(idx)


def _inplane(shape_axis: int, struct2d: np.ndarray) -> np.ndarray:
    return np.expand_dims(struct2d, shape_axis)


_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def envelope_and_material(ct: np.ndarray, axis: int, zooms: Sequence[float], close_mm: float = 5.0
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per slice: the log's envelope (the largest material piece with the big pieces near it, holes filled, closed
    with a *close_mm* disc so crack mouths are inside), the material mask, the envelope's centre (voxels) and
    equivalent radius (mm). Taken from the CT, not the labels: on some logs the labels call outside air wood.

    A section split by a wide crack is one log: the background step's join (`background.log_slice`) keeps the smaller
    half and the crack inside the envelope (review 2, 2026-10-25: on DUB_13 and DUB_18 the largest piece alone left
    them out and the crack between the halves was coded Background)."""
    from wood_seg.annotation.background import PIECE_GAP_MM, PIECE_MM2
    from wood_seg.annotation.bark.surface import MIN_LOG_VOXELS, STRUCT8, _envelope, air_threshold

    sp = np.array([z for i, z in enumerate(zooms) if i != axis], float)
    thr = air_threshold(ct)
    n = ct.shape[axis]
    env = np.zeros(ct.shape, bool)
    mat = np.zeros(ct.shape, bool)
    centre = np.full((n, 2), np.nan)
    radius = np.full(n, np.nan)
    if thr is None:
        return env, mat, centre, radius
    for z in range(n):
        sl = np.asarray(ct[_sl(axis, z, z + 1)]).squeeze(axis)
        m = sl > thr
        lab, k = ndi.label(m, structure=STRUCT8)
        if not k:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        main = int(np.argmax(sizes))
        if ndi.binary_fill_holes(lab == main).sum() < MIN_LOG_VOXELS:
            continue
        joined = lab == main
        big = [i for i in np.flatnonzero(sizes * float(sp[0] * sp[1]) >= PIECE_MM2) if i != main]
        while big:
            dist = ndi.distance_transform_edt(~joined, sampling=sp)
            near = [i for i in big if float(ndi.minimum(dist, lab, i)) <= PIECE_GAP_MM]
            if not near:
                break
            joined |= np.isin(lab, near)
            big = [i for i in big if i not in near]
        log = _envelope(ndi.binary_fill_holes(joined), sp, close_mm)
        env[_sl(axis, z, z + 1)] = np.expand_dims(log, axis)
        mat[_sl(axis, z, z + 1)] = np.expand_dims(m, axis)
        r, c = np.nonzero(log)
        centre[z] = (r.mean(), c.mean())
        radius[z] = math.sqrt(log.sum() * sp[0] * sp[1] / math.pi)
    return env, mat, centre, radius


def _dark_parts(ct, material, seeds, zooms, axis, air, p: Params) -> Tuple[np.ndarray, np.ndarray]:
    """Gap (half air in the 3-slice mean) and centre line (of the 5-slice mean, along the seed band), chunk by chunk."""
    n = ct.shape[axis]
    halo = max(p.line_slices, int(math.ceil(6.0 / zooms[axis]))) + 1
    gap = np.zeros(ct.shape, bool)
    line = np.zeros(ct.shape, bool)
    for a in range(0, n, p.chunk):
        b = min(a + p.chunk, n)
        lo, hi = max(a - halo, 0), min(b + halo, n)
        sub = np.asarray(ct[_sl(axis, lo, hi)], np.float32)
        m = np.asarray(material[_sl(axis, lo, hi)])
        d = darkness(sub, local_wood(sub, m, zooms, axis, air), air)
        keep = _sl(axis, a - lo, b - lo)
        gap[_sl(axis, a, b)] = (slab_mean(d, axis, p.gap_slices) >= p.d_gap)[keep]
        line[_sl(axis, a, b)] = centre_line(slab_mean(d, axis, p.line_slices), np.asarray(seeds[_sl(axis, lo, hi)]),
                                            axis, zooms, p.d_line)[keep]
    return gap, line


def corridor(seeds: np.ndarray, zooms: Sequence[float], axis: int, p: Params) -> np.ndarray:
    inplane = min(z for i, z in enumerate(zooms) if i != axis)
    out = ndi.binary_dilation(seeds, _inplane(axis, _CROSS), iterations=max(int(math.ceil(p.corridor_mm / inplane)), 1))
    n = int(round(p.corridor_along_mm / zooms[axis]))
    if n > 0:
        out = ndi.maximum_filter1d(out.view(np.uint8), size=2 * n + 1, axis=axis, mode="constant").astype(bool)
    return out


def size_rules(crack: np.ndarray, zooms: Sequence[float], axis: int, p: Params) -> np.ndarray:
    """Drop components shorter than min_along_mm along the log (unless they touch the first or last slice,
    where the crack may continue outside the volume) or smaller than speck_mm3."""
    lab, k = ndi.label(crack, STRUCT26)
    if not k:
        return crack
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    keep = np.zeros(k + 1, bool)
    n = crack.shape[axis]
    vox = float(np.prod(zooms))
    for i, s in enumerate(ndi.find_objects(lab), start=1):
        a, b = s[axis].start, s[axis].stop
        long_enough = (b - a) * zooms[axis] >= p.min_along_mm or a == 0 or b == n
        keep[i] = long_enough and sizes[i] * vox >= p.speck_mm3
    return keep[lab]


def redraw(ct: np.ndarray, seeds: np.ndarray, envelope: np.ndarray, material: np.ndarray, zooms: Sequence[float],
           axis: int, air: float, p: Params = Params()) -> Tuple[np.ndarray, np.ndarray]:
    """(core, crack). core: the gap near the seeds and the centre line in the seed band, in the envelope,
    connected to a seed.
    crack: core plus the in-plane margin, clipped to the envelope, after the size rules."""
    seeds = np.asarray(seeds, bool) & envelope
    gap, line = _dark_parts(ct, material, seeds, zooms, axis, air, p)
    # a gap may grow along the log beyond the seeds; a thin line stays in the seed band (one voxel of slack,
    # inside centre_line): beyond it, earlywood rings are as dark as a thin crack
    core = ((gap & corridor(seeds, zooms, axis, p)) | line) & envelope
    del gap, line
    lab, k = ndi.label(core, STRUCT26)
    if k:
        hit = np.unique(lab[ndi.binary_dilation(seeds, STRUCT26) & core])
        keep = np.zeros(k + 1, bool)
        keep[hit] = True
        keep[0] = False
        core = keep[lab]
    del lab
    return core, finish(core, envelope, zooms, axis, p)


def finish(core: np.ndarray, envelope: np.ndarray, zooms: Sequence[float], axis: int, p: Params = Params(),
           sizes: bool = True) -> np.ndarray:
    """The label from a core: the in-plane margin, clipped to the envelope, then the size rules (unless *sizes* is off)."""
    crack = core
    if p.margin_vox > 0:
        crack = ndi.binary_dilation(core, _inplane(axis, _CROSS), iterations=p.margin_vox)
    return size_rules(crack & envelope, zooms, axis, p) if sizes else crack & envelope
