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
WIDE = 15                # an estimate further than OUTLIER_MM from the running median over this many is dropped
OUTLIER_MM = 8.0         # (a spike of the voted line shorter than WIDE // 2 estimates; a step, as at a fork, stays)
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


RING_R_MM = (4.0, 40.0)  # radii whose rings judge a centre (near the pith the rings are nearly circles)
RING_SEARCH_MM = 12.0
RING_HP_MM = 4.0


def ring_sharpness(img: np.ndarray, sp: Sequence[float], centre_mm: Tuple[float, float],
                   r_mm: Tuple[float, float] = RING_R_MM, mask: Optional[np.ndarray] = None) -> float:
    """How sharp the rings are in the angular mean of the polar image about *centre_mm* (row, col in mm): the
    variance of the mean radial profile's high-pass. Only at the true ring centre do the rings line up across angles;
    off centre the mean blurs them. Rays and radial cracks hardly change an angular mean."""
    dr = float(min(sp)) / 2
    r = np.arange(r_mm[0], r_mm[1], dr)
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    yy = (centre_mm[0] + r[:, None] * np.sin(th)[None, :]) / sp[0]
    xx = (centre_mm[1] + r[:, None] * np.cos(th)[None, :]) / sp[1]
    P = ndi.map_coordinates(np.asarray(img, np.float32), [yy, xx], order=1, cval=np.nan)
    if mask is not None:
        ok = ndi.map_coordinates(mask.astype(np.uint8), [yy, xx], order=0, cval=0).astype(bool)
        P = np.where(ok, P, np.nan)
    with np.errstate(all="ignore"):
        good = np.isfinite(P).mean(axis=0) > 0.9                # whole rays of clear wood only
        if good.sum() < 90:
            return float("nan")
        prof = np.nanmean(P[:, good], axis=1)
    hp = prof - ndi.uniform_filter1d(prof, max(3, int(round(RING_HP_MM / dr))), mode="nearest")
    return float(np.var(hp))


def ring_centre(img: np.ndarray, sp: Sequence[float], guess: Tuple[float, float], search_mm: float = RING_SEARCH_MM,
                mask: Optional[np.ndarray] = None) -> Tuple[Optional[Tuple[float, float]], float]:
    """The ring centre (row, col in voxels) near *guess* (voxels): the sharpest angular-mean rings on a 1 mm grid, then
    a 0.25 mm grid. Also the sharpness ratio best / at the guess (about 1 when the guess is already the centre)."""
    g = np.array([guess[0] * sp[0], guess[1] * sp[1]])

    def best(c0, half, step):
        offs = np.arange(-half, half + 1e-6, step)
        sc = np.full((len(offs), len(offs)), np.nan)
        for i, a in enumerate(offs):
            for j, b in enumerate(offs):
                sc[i, j] = ring_sharpness(img, sp, (c0[0] + a, c0[1] + b), mask=mask)
        if np.all(np.isnan(sc)):
            return None, sc
        i, j = np.unravel_index(int(np.nanargmax(sc)), sc.shape)
        return c0 + np.array([offs[i], offs[j]]), sc

    c1, _ = best(g, search_mm, 1.0)
    if c1 is None:
        return None, float("nan")
    c2, _ = best(c1, 1.0, 0.25)
    s0 = ring_sharpness(img, sp, tuple(g), mask=mask)
    s2 = ring_sharpness(img, sp, tuple(c2), mask=mask)
    return (float(c2[0] / sp[0]), float(c2[1] / sp[1])), float(s2 / s0) if s0 > 0 else float("nan")


REFINE_SLAB = 7          # slices averaged for a ring centre (rings run along the log, noise does not)
REFINE_SEARCH_MM = 8.0
MIN_RATIO = 1.0          # a ring centre whose rings are no sharper than at the voted point is not used


def refine_line(ct: np.ndarray, labels: np.ndarray, zooms: Sequence[float], axis: int, voted: np.ndarray,
                step: int = STEP) -> Tuple[np.ndarray, list]:
    """The pith line moved onto the ring centres: on every *step*-th slice, `ring_centre` within REFINE_SEARCH_MM of
    the voted line (on a slab of REFINE_SLAB slices, healthy wood only), then a running median along the log and
    linear interpolation. Where no ring centre is found the voted line stays; estimates far from the running median over
WIDE estimates (a short spike of the voted line) are dropped and the line interpolated over them. Returns the line and one record per
    estimate (z, voted, ring centre, offset mm, sharpness ratio, used)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = labels.shape[axis]
    h = REFINE_SLAB // 2
    recs, zs, cs = [], [], []
    for z in range(h, n - h, step):
        if np.isnan(voted[z, 0]):
            continue
        L = _slice(labels, axis, z)
        if (L == 7).any() or (L == 1).sum() < 2000:
            continue
        g = np.mean([_slice(ct, axis, zz).astype(np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        c, ratio = ring_centre(g, sp, tuple(voted[z]), search_mm=REFINE_SEARCH_MM, mask=L == 1)
        used = c is not None and np.isfinite(ratio) and ratio >= MIN_RATIO
        off = None if c is None else float(np.hypot((c[0] - voted[z, 0]) * sp[0], (c[1] - voted[z, 1]) * sp[1]))
        recs.append({"z": int(z), "voted": [round(float(v), 2) for v in voted[z]],
                     "ring": None if c is None else [round(v, 2) for v in c], "offset_mm": off,
                     "ratio": None if not np.isfinite(ratio) else round(float(ratio), 3), "used": bool(used)})
        zs.append(z)
        cs.append(c if used else tuple(voted[z]))
    out = voted.copy()
    if len(zs) < 2:
        return out, recs
    v = np.array(cs, float)
    zs = np.array(zs)
    keep = _inliers(v, sp)
    for r, k in zip(recs, keep):
        r["outlier"] = not bool(k)
    hh = SMOOTH // 2
    vk, zk = v[keep], zs[keep]
    medk = np.array([np.median(vk[max(0, i - hh): i + hh + 1], axis=0) for i in range(len(vk))])
    for k in range(2):
        out[:, k] = np.interp(np.arange(n), zk, medk[:, k])
    med = np.stack([np.interp(zs, zk, medk[:, k]) for k in range(2)], 1)
    for r, m in zip(recs, med):                                 # residual of each estimate from the smoothed line
        r["residual_mm"] = None if r["ring"] is None else round(float(np.hypot(
            (r["ring"][0] - m[0]) * sp[0], (r["ring"][1] - m[1]) * sp[1])), 2)
    return out, recs


def _inliers(v: np.ndarray, sp: Sequence[float], wide: int = WIDE, tol_mm: float = OUTLIER_MM) -> np.ndarray:
    """Estimates within tol_mm of the running median over *wide* estimates (all of them if fewer than 3 remain)."""
    hw = wide // 2
    med = np.array([np.median(v[max(0, i - hw): i + hw + 1], axis=0) for i in range(len(v))])
    keep = np.hypot((v[:, 0] - med[:, 0]) * sp[0], (v[:, 1] - med[:, 1]) * sp[1]) <= tol_mm
    return keep if keep.sum() >= 3 else np.ones(len(v), bool)


GLOBAL_GRID_MM = 5.0     # the fallback: ring sharpness on this grid over the whole wood
GLOBAL_STEP = 16         # slices between estimates
JUMP_MM = 5.0            # a jump of this many mm between estimates costs as much as the worst cell
MAX_JUMP_MM = 15.0       # and no jump between estimates is longer
OUTSIDE_COST = 2.0       # a cell outside the slice's clear wood (worse than the worst cell in it)


def sharpness_grid(img: np.ndarray, sp: Sequence[float], wood: np.ndarray, gy: np.ndarray, gx: np.ndarray
                   ) -> np.ndarray:
    """`ring_sharpness` at every grid point (rows gy, cols gx in voxels) at least 10 mm inside the wood, NaN elsewhere."""
    inner = ndi.binary_erosion(wood, iterations=int(round(10 / min(sp))))   # the pith is not within 10 mm of the edge
    S = np.full((len(gy), len(gx)), np.nan)
    for i, y in enumerate(gy):
        for j, x in enumerate(gx):
            if inner[int(y), int(x)]:
                S[i, j] = ring_sharpness(img, sp, (y * sp[0], x * sp[1]), mask=wood)
    return S


def grid_path(costs: Sequence[np.ndarray], cell_mm: float, jump_mm: float = JUMP_MM,
              max_jump_mm: float = MAX_JUMP_MM) -> list:
    """The cheapest path through a stack of cost grids (one per estimate), every cell a state: the sum of the cells'
    costs plus each step's length / jump_mm, steps longer than max_jump_mm forbidden. Returns one (row, col) per grid."""
    R = int(max_jump_mm // cell_mm)
    offs = [(di, dj) for di in range(-R, R + 1) for dj in range(-R, R + 1) if np.hypot(di, dj) * cell_mm <= max_jump_mm]
    pen = [np.hypot(di, dj) * cell_mm / jump_mm for di, dj in offs]
    acc = costs[0].astype(float)
    back = []
    for C in costs[1:]:
        P = np.pad(acc, R, constant_values=np.inf)
        h, w = acc.shape
        best = np.full(acc.shape, np.inf)
        arg = np.zeros(acc.shape, np.int32)
        for k, ((di, dj), q) in enumerate(zip(offs, pen)):
            cand = P[R + di: R + di + h, R + dj: R + dj + w] + q     # coming from (i + di, j + dj)
            better = cand < best
            best[better], arg[better] = cand[better], k
        back.append(arg)
        acc = C + best
    i, j = np.unravel_index(int(np.argmin(acc)), acc.shape)
    path = [(int(i), int(j))]
    for arg in reversed(back):
        di, dj = offs[arg[i, j]]
        i, j = i + di, j + dj
        path.append((int(i), int(j)))
    return path[::-1]


def fallback_line(ct: np.ndarray, labels: np.ndarray, zooms: Sequence[float], axis: int, step: int = GLOBAL_STEP
                  ) -> Tuple[np.ndarray, list]:
    """The pith line where the voted line fails (a fork, an off-centre pith, rot or a star shake at the centre): the ring
    sharpness on a GLOBAL_GRID_MM grid over the whole wood on every *step*-th slice (each cell's cost 1 - sharpness /
    the slice's best), the cheapest path through all cells along the log (`grid_path`: a jump of JUMP_MM costs 1, none
    longer than MAX_JUMP_MM), then each chosen cell refined by `ring_centre`. Where a log forks, the path keeps to one
    stem. Returns the line (interpolated; held constant past the first and last estimate) and one record per estimate."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = labels.shape[axis]
    h = REFINE_SLAB // 2
    shape = [s for k, s in enumerate(labels.shape) if k != axis]
    gy = np.arange(0, shape[0], GLOBAL_GRID_MM / sp[0])
    gx = np.arange(0, shape[1], GLOBAL_GRID_MM / sp[1])
    zs, imgs, woods, costs = [], [], [], []
    for z in range(h, n - h, step):
        L = _slice(labels, axis, z)
        wood = L == 1
        if (L == 7).any() or wood.sum() < 2000:
            continue
        g = np.mean([_slice(ct, axis, zz).astype(np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        S = sharpness_grid(g, sp, wood, gy, gx)
        if not np.isfinite(S).any():
            continue
        zs.append(z)
        imgs.append(g)
        woods.append(wood)
        costs.append(np.where(np.isfinite(S), 1.0 - S / np.nanmax(S), OUTSIDE_COST))
    out = np.full((n, 2), np.nan)
    if not zs:
        return out, []
    path = grid_path(costs, GLOBAL_GRID_MM)
    pts, recs = [], []
    for z, g, wood, C, (i, j) in zip(zs, imgs, woods, costs, path):
        c, _ = ring_centre(g, sp, (gy[i], gx[j]), search_mm=GLOBAL_GRID_MM, mask=wood)
        pt = c if c is not None else (gy[i], gx[j])
        pts.append(pt)
        recs.append({"z": int(z), "chosen": [round(float(v), 1) for v in pt], "cell_cost": round(float(C[i, j]), 3),
                     "best_cell_cost_mm": round(float(np.hypot(*((np.array(np.unravel_index(np.argmin(C), C.shape))
                                                                   - (i, j)) * GLOBAL_GRID_MM))), 1)})
    pts = np.array(pts)
    for d in range(2):
        out[:, d] = np.interp(np.arange(n), zs, pts[:, d])
    return out, recs
