"""Redraw cracks from the CT: the gap (at least half air) and the centre line of sub-voxel cracks, plus a margin."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import darkness, local_wood, slab_mean

# in-plane neighbour offsets across which a line voxel must be a local maximum: 0, 90, 45, -45 degrees
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def ridge(d: np.ndarray, axis: Optional[int], d_min: float) -> np.ndarray:
    """Voxels at least *d_min* dark that are a local maximum across at least one in-plane direction.

    A crack thinner than a voxel never reaches half air; its darkest line is what remains of it. Local
    maximum: not below either neighbour and above at least one, so a flat dark plateau is no line.
    *axis* is the log axis of a 3-D array (each slice is treated alone), None for a 2-D image.
    """
    d = np.asarray(d, np.float32)
    v = d[None] if axis is None else np.moveaxis(d, axis, 0)
    p = np.pad(v, ((0, 0), (1, 1), (1, 1)), constant_values=np.inf)      # a border voxel never wins
    h, w = v.shape[1:]
    c = p[:, 1:h + 1, 1:w + 1]
    out = np.zeros(v.shape, bool)
    for dy, dx in _DIRS:
        a = p[:, 1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        b = p[:, 1 - dy:h + 1 - dy, 1 - dx:w + 1 - dx]
        out |= (c >= a) & (c >= b) & ((c > a) | (c > b))
    out &= v >= d_min
    return out[0] if axis is None else np.moveaxis(out, 0, axis)


STRUCT26 = np.ones((3, 3, 3), bool)


@dataclass
class Params:
    d_gap: float = 0.5               # at least half air: the gap
    d_line: float = 0.15             # centre line of a sub-voxel crack: at least this dark in the 2 mm average
    margin_vox: int = 1              # in-plane margin on each side (the user's choice, 2026-10-11)
    corridor_mm: float = 3.0         # the redraw stays this close to the seeds in-plane ...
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
    """Per slice: the log's envelope (largest material piece, holes filled, closed with a *close_mm* disc so
    crack mouths are inside), the material mask, the envelope's centre (voxels) and equivalent radius (mm).
    Taken from the CT, not the labels: on some logs the labels call outside air wood."""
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
        log = ndi.binary_fill_holes(lab == int(np.argmax(sizes)))
        if log.sum() < MIN_LOG_VOXELS:
            continue
        log = _envelope(log, sp, close_mm)
        env[_sl(axis, z, z + 1)] = np.expand_dims(log, axis)
        mat[_sl(axis, z, z + 1)] = np.expand_dims(m, axis)
        r, c = np.nonzero(log)
        centre[z] = (r.mean(), c.mean())
        radius[z] = math.sqrt(log.sum() * sp[0] * sp[1] / math.pi)
    return env, mat, centre, radius


def _dark_parts(ct, material, zooms, axis, air, p: Params) -> Tuple[np.ndarray, np.ndarray]:
    """Gap (half air in the 3-slice mean) and centre line (ridge of the 5-slice mean), chunk by chunk."""
    n = ct.shape[axis]
    halo = max(p.line_slices, int(round(4.0 / zooms[axis]))) + 1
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
        line[_sl(axis, a, b)] = ridge(slab_mean(d, axis, p.line_slices), axis, p.d_line)[keep]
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
    """(core, crack). core: gap and centre line near the seeds, in the envelope, connected to a seed.
    crack: core plus the in-plane margin, clipped to the envelope, after the size rules."""
    seeds = np.asarray(seeds, bool) & envelope
    gap, line = _dark_parts(ct, material, zooms, axis, air, p)
    core = (gap | line) & corridor(seeds, zooms, axis, p) & envelope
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


def finish(core: np.ndarray, envelope: np.ndarray, zooms: Sequence[float], axis: int, p: Params = Params()) -> np.ndarray:
    """The label from a core: the in-plane margin, clipped to the envelope, then the size rules."""
    crack = core
    if p.margin_vox > 0:
        crack = ndi.binary_dilation(core, _inplane(axis, _CROSS), iterations=p.margin_vox)
    return size_rules(crack & envelope, zooms, axis, p)
