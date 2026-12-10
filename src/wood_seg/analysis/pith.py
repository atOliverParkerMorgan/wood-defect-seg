"""The pith line of a log from its CT: the centre of the growth rings, slice by slice (docs/NEXT_PHASE.md, 2.1).

Growth rings are near-circles round the pith, so the grey-level gradient at a ring edge points at the pith (or away
from it). Every strong edge voxel of a cross-section votes along its gradient line; the accumulator peaks at the pith
(the idea of PithExtract, Boukadida et al. 2012, and of Longuetaud et al. 2004). Votes come only from wood, not from
bark, air or the outline of the log. The line is estimated on every STEP-th slice and smoothed along the log (a running
median, then linear interpolation), because single slices are noisy where a knot or a crack crosses the rings.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

STEP = 8                 # slices between estimates
EDGE_SHARE = 0.15        # the strongest share of wood voxels' gradients vote
REACH_MM = 220.0         # how far a vote line reaches each way
SMOOTH = 5               # running median over this many estimates
MAX_VOTERS = 12000


def _slice(vol: np.ndarray, axis: int, z: int) -> np.ndarray:
    idx = [slice(None)] * 3
    idx[axis] = int(z)
    return np.asarray(vol[tuple(idx)])


def slice_centre(ct: np.ndarray, wood: np.ndarray, sp: Sequence[float], rng: Optional[np.random.Generator] = None
                 ) -> Optional[Tuple[float, float]]:
    """The pith of one cross-section (row, col in voxels), or None when the slice has too little wood."""
    if wood.sum() < 500:
        return None
    rng = rng or np.random.default_rng(0)
    img = ndi.gaussian_filter(ct.astype(np.float32), 1.0)
    gy = ndi.sobel(img, 0) / sp[0]
    gx = ndi.sobel(img, 1) / sp[1]
    mag = np.hypot(gy, gx)
    inner = ndi.binary_erosion(wood, iterations=3)          # not the outline of the wood
    m = mag[inner]
    if m.size < 100:
        return None
    thr = np.quantile(m, 1 - EDGE_SHARE)
    ys, xs = np.nonzero(inner & (mag >= thr))
    if len(ys) > MAX_VOTERS:
        k = rng.choice(len(ys), MAX_VOTERS, replace=False)
        ys, xs = ys[k], xs[k]
    uy = (gy[ys, xs] / mag[ys, xs]).astype(np.float32)
    ux = (gx[ys, xs] / mag[ys, xs]).astype(np.float32)
    step = float(min(sp))
    t = np.arange(-REACH_MM, REACH_MM + step, step, dtype=np.float32)
    py = ys[:, None] + t[None, :] * uy[:, None] / sp[0]
    px = xs[:, None] + t[None, :] * ux[:, None] / sp[1]
    ok = (py >= 0) & (py < ct.shape[0] - 0.5) & (px >= 0) & (px < ct.shape[1] - 0.5)
    iy, ix = np.rint(py[ok]).astype(np.int64), np.rint(px[ok]).astype(np.int64)
    acc = np.bincount(iy * ct.shape[1] + ix, minlength=ct.size).reshape(ct.shape).astype(np.float32)
    acc *= ndi.binary_dilation(wood, iterations=2)           # the pith lies in the wood
    acc = ndi.gaussian_filter(acc, 2.0)
    r, c = np.unravel_index(int(np.argmax(acc)), acc.shape)
    return float(r), float(c)


def pith_line(ct: np.ndarray, labels: np.ndarray, zooms: Sequence[float], axis: int, step: int = STEP
              ) -> np.ndarray:
    """(n_slices, 2) pith positions (in-plane voxel indices, axes in increasing order without *axis*); NaN where no
    slice near has wood. Wood = labels 1-3 (healthy wood, knot, rot)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = labels.shape[axis]
    zs = list(range(0, n, step))
    est = np.full((len(zs), 2), np.nan)
    rng = np.random.default_rng(0)
    for i, z in enumerate(zs):
        L = _slice(labels, axis, z)
        c = slice_centre(_slice(ct, axis, z), np.isin(L, (1, 2, 3)), sp, rng)
        if c is not None:
            est[i] = c
    ok = ~np.isnan(est[:, 0])
    out = np.full((n, 2), np.nan)
    if ok.sum() == 0:
        return out
    good = est[ok]
    if len(good) >= SMOOTH:                                  # running median: a knot or a crack throws single slices off
        h = SMOOTH // 2
        med = np.array([np.median(good[max(0, i - h): i + h + 1], axis=0) for i in range(len(good))])
    else:
        med = good
    zz = np.asarray(zs)[ok]
    for k in range(2):
        out[:, k] = np.interp(np.arange(n), zz, med[:, k])
    return out
