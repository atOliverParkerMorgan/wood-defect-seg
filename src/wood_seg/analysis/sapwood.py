"""Heartwood/sapwood boundary: feasibility measures in the polar frame of the bark line (docs/specs/VALUE_7_12.md, 9a).

Physics: oak sapwood is the outer 10-30 rings, without tyloses, and dries faster than heartwood. A stored log's
sapwood therefore loses water and density, so in CT it is a darker band under the bark that runs parallel to the
rings. The boundary is a grey step a few mm to a few cm under the cambium (the bark layer's inner edge), level in a
frame unwrapped along that edge. A fresh log may show no step at all.

A slab (several slices averaged along the log: the rings run along it, the noise does not) is unwrapped below the inner
edge of the bark layer: rows = depth below that edge (DR mm apart), columns = angle (N_COLS). Only healthy wood counts
(knots, rot, cracks and galleries are masked). Then, per angular sector, the median grey profile over depth; its step
(mean over HALF_MM above minus HALF_MM below) in the search range; and the ring-to-ring variation (the profile's
high-pass) as the scale a step must beat.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import warnings

import numpy as np
from scipy import ndimage as ndi

WOOD, KNOT, ROT, BARK, CRACK, INSECT = 1, 2, 3, 4, 5, 6
INSIDE = (WOOD, KNOT, ROT, CRACK, INSECT)       # under the bark layer
N_COLS = 720
DR = 0.25
N_HARM = 24              # the inner bark edge, smoothed to features over ~1/24 of the circumference
EDGE_MED_DEG = 4.0       # running median of the edge radius over this arc (notches, mouths)
HALF_MM = 3.0
RING_HP_MM = 4.0         # ring-to-ring variation: the profile minus its running mean over this
SEARCH_MM = (5.0, 60.0)
N_SECT = 8
MIN_WOOD = 0.5           # a row of a sector counts when at least this share of its columns is healthy wood


@dataclass
class Strip:
    depth: np.ndarray        # (rows,) mm below the inner bark edge
    theta: np.ndarray        # (N_COLS,) rad; row axis = sin, column axis = cos
    grey: np.ndarray         # (rows, N_COLS) CT
    wood: np.ndarray         # (rows, N_COLS) bool: healthy wood
    centre: np.ndarray       # (2,) mm
    r_edge: np.ndarray       # (N_COLS,) mm: radius of the inner bark edge
    has_bark: np.ndarray     # (N_COLS,) bool: bark layer above the edge at this angle


def _largest(mask: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


def edge_radius(labels: np.ndarray, sp: Sequence[float], n_harm: int = N_HARM, med_deg: float = EDGE_MED_DEG
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (mm), angles and the radius (mm) of the outline of what lies under the bark layer, per angle.

    The radius is the outermost inside voxel along each ray, median-filtered over EDGE_MED_DEG and low-passed to
    N_HARM harmonics (the cambium is smooth; crack mouths and sawn notches are not).
    """
    inside = ndi.binary_fill_holes(_largest(np.isin(labels, INSIDE)))
    ys, xs = np.nonzero(inside)
    c = np.array([ys.mean() * sp[0], xs.mean() * sp[1]])
    theta = np.linspace(0, 2 * np.pi, N_COLS, endpoint=False)
    rmax = float(np.hypot(*(np.array(labels.shape) * np.asarray(sp))))
    r = np.arange(0, rmax, DR)
    yy = (c[0] + r[:, None] * np.sin(theta)[None, :]) / sp[0]
    xx = (c[1] + r[:, None] * np.cos(theta)[None, :]) / sp[1]
    on = ndi.map_coordinates(inside.astype(np.uint8), [yy, xx], order=0, cval=0).astype(bool)
    last = np.where(on.any(0), on.shape[0] - 1 - np.argmax(on[::-1], axis=0), 0)
    rad = r[last]
    k = max(1, int(round(med_deg / (360.0 / N_COLS))))
    rad = ndi.median_filter(rad, size=2 * k + 1, mode="wrap")
    F = np.fft.rfft(rad)
    F[n_harm + 1:] = 0
    return c, theta, np.fft.irfft(F, n=N_COLS)


def unwrap(ct_slab: np.ndarray, labels: np.ndarray, sp: Sequence[float], depth_mm: float = 90.0,
           up_mm: float = 4.0, n_harm: int = N_HARM) -> Strip:
    """The polar strip of one slab below the inner bark edge (rows from up_mm above it to depth_mm below)."""
    c, theta, r_edge = edge_radius(labels, sp, n_harm=n_harm)
    depth = np.arange(-up_mm, depth_mm, DR)
    R = np.clip(r_edge[None, :] - depth[:, None], 0, None)
    yy = (c[0] + R * np.sin(theta)[None, :]) / sp[0]
    xx = (c[1] + R * np.cos(theta)[None, :]) / sp[1]
    grey = ndi.map_coordinates(np.asarray(ct_slab, np.float32), [yy, xx], order=1, cval=np.nan)
    L = ndi.map_coordinates(labels, [yy, xx], order=0, cval=0)
    above = depth < 0
    has_bark = (L[above] == BARK).any(axis=0)
    return Strip(depth, theta, grey, L == WOOD, c, r_edge, has_bark)


def _running_mean(x: np.ndarray, n: int, axis: int = 0) -> np.ndarray:
    return ndi.uniform_filter1d(x, size=max(1, n), axis=axis, mode="nearest")


def sector_profiles(s: Strip, n_sect: int = N_SECT) -> np.ndarray:
    """(n_sect, rows) median healthy-wood grey per depth in each angular sector; NaN where too little wood."""
    out = np.full((n_sect, len(s.depth)), np.nan)
    cols = np.array_split(np.arange(N_COLS), n_sect)
    for i, cc in enumerate(cols):
        g = np.where(s.wood[:, cc], s.grey[:, cc], np.nan)
        share = s.wood[:, cc].mean(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(g, axis=1)
        med[share < MIN_WOOD] = np.nan
        out[i] = med
    return out


def step(profile: np.ndarray, half_mm: float = HALF_MM) -> np.ndarray:
    """mean over half_mm above minus half_mm below each depth (positive: brighter above, i.e. lighter outer wood)."""
    h = int(round(half_mm / DR))
    p = np.asarray(profile, float)
    n = len(p)
    out = np.full(n, np.nan)
    with np.errstate(all="ignore"):
        for i in range(h, n - h):
            a, b = p[i - h:i], p[i:i + h]
            if np.isnan(a).mean() < 0.5 and np.isnan(b).mean() < 0.5:
                out[i] = np.nanmean(a) - np.nanmean(b)
    return out


def ring_variation(s: Strip, lo_mm: float = SEARCH_MM[0], hi_mm: float = SEARCH_MM[1]) -> float:
    """Median over columns of the std of a column's high-passed grey profile (ring to ring) in [lo, hi] mm."""
    g = np.where(s.wood, s.grey, np.nan)
    rows = (s.depth >= lo_mm) & (s.depth <= hi_mm)
    filled = np.where(np.isnan(g), np.nanmedian(g, axis=0, keepdims=True), g)
    hp = filled - _running_mean(filled, int(round(RING_HP_MM / DR)), axis=0)
    hp = np.where(np.isnan(g), np.nan, hp)[rows]
    ok = np.isfinite(hp).sum(0) > 0.5 * rows.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmedian(np.nanstd(hp[:, ok], axis=0))) if ok.any() else float("nan")


def feasibility(s: Strip, search=SEARCH_MM) -> Dict:
    """Per sector: the strongest step in the search range (depth, size, sign), its size in ring-variation units, and
    the step's spread between sectors. A visible boundary: |step| several times the ring variation in most sectors,
    at depths that change slowly from sector to sector."""
    prof = sector_profiles(s)
    rv = ring_variation(s, *search)
    rows = (s.depth >= search[0]) & (s.depth <= search[1])
    sect: List[Dict] = []
    for i, p in enumerate(prof):
        st = step(p)
        st_in = np.where(rows, st, np.nan)
        if np.all(np.isnan(st_in)):
            sect.append({"sector": i, "depth_mm": None, "step": None, "z": None})
            continue
        k = int(np.nanargmax(np.abs(st_in)))
        # the null: steps of the same profile deeper than the search range (heartwood)
        deep = st[(s.depth > search[1] + HALF_MM) & np.isfinite(st)]
        null = float(np.nanstd(deep)) if deep.size > 8 else float("nan")
        sect.append({"sector": i, "depth_mm": round(float(s.depth[k]), 2), "step": round(float(st[k]), 1),
                     "z": round(float(abs(st[k]) / rv), 2) if rv > 0 else None,
                     "z_deep": round(float(abs(st[k]) / null), 2) if null and null > 0 else None})
    d = np.array([x["depth_mm"] for x in sect if x["depth_mm"] is not None], float)
    zz = np.array([x["z"] for x in sect if x["z"] is not None], float)
    return {"ring_variation": round(rv, 1), "sectors": sect,
            "median_z": round(float(np.median(zz)), 2) if zz.size else None,
            "depth_median_mm": round(float(np.median(d)), 2) if d.size else None,
            "depth_iqr_mm": round(float(np.subtract(*np.percentile(d, [75, 25]))), 2) if d.size else None,
            "bark_share": round(float(s.has_bark.mean()), 3)}


def local_contrast(grey: np.ndarray, wood: Optional[np.ndarray] = None, rows_mm: float = 4.0, cols_deg: float = 6.0
                   ) -> np.ndarray:
    """(grey - running mean) / running std over rows_mm x cols_deg (the strips earlier sessions read rings from)."""
    g = np.where(np.isfinite(grey), grey, np.nanmedian(grey))
    size = (max(1, int(round(rows_mm / DR))), max(1, int(round(cols_deg / (360.0 / N_COLS)))))
    m = ndi.uniform_filter(g, size=size, mode=("nearest", "wrap"))
    v = ndi.uniform_filter(g * g, size=size, mode=("nearest", "wrap")) - m * m
    out = (g - m) / np.sqrt(np.maximum(v, 1e-6))
    if wood is not None:
        out = np.where(wood, out, np.nan)
    return out


# --- 9b: the step as a layer ------------------------------------------------------------------------------------------
# On the dark-band logs the step found here is the foot of a band of 3-7 rings: probably the dried outer part of the
# sapwood, not the heartwood/sapwood boundary (scripts/value/dry_band_layer.py, decided 2026-11-27). The functions
# find a darker-above step under the bark whatever it is.
SMOOTH_DEG = 8.0         # the step map is averaged over this arc (rings run along the angle, noise does not)
Z_FULL = 4.0             # a step of this many ring variations (darker above) costs 0; no step or a lighter one costs 1
NAN_COST = 0.9           # where there is no healthy wood to judge by
MAX_JUMP_MM = 0.5        # between neighbouring columns (0.5 degrees apart)
MU = 0.15                # cost per mm away from the prior (the neighbouring slabs' boundary), when one is given
RING_MIN_MM = 1.0        # rings closer than this are not counted separately


def _angular_nanmean(a: np.ndarray, cols: int) -> np.ndarray:
    ok = np.isfinite(a)
    num = ndi.uniform_filter1d(np.where(ok, a, 0.0), cols, axis=1, mode="wrap")
    den = ndi.uniform_filter1d(ok.astype(float), cols, axis=1, mode="wrap")
    with np.errstate(all="ignore"):
        return np.where(den > 0.3, num / den, np.nan)


def step_map(s: Strip, smooth_deg: float = SMOOTH_DEG, half_mm: float = HALF_MM) -> np.ndarray:
    """(rows, N_COLS) the grey step at each depth (mean over half_mm above minus below, healthy wood, averaged over
    smooth_deg of arc) in units of the strip's ring-to-ring variation. Negative: darker above, as sapwood over heartwood."""
    g = _angular_nanmean(np.where(s.wood, s.grey, np.nan), max(1, int(round(smooth_deg / (360.0 / N_COLS)))))
    h = int(round(half_mm / DR))
    ok = np.isfinite(g)
    c = np.cumsum(np.vstack([np.zeros((1, g.shape[1])), np.where(ok, g, 0.0)]), axis=0)
    k = np.cumsum(np.vstack([np.zeros((1, g.shape[1])), ok.astype(float)]), axis=0)
    out = np.full(g.shape, np.nan)
    i = np.arange(h, g.shape[0] - h)
    na, nb = k[i] - k[i - h], k[i + h] - k[i]
    with np.errstate(all="ignore"):
        above = (c[i] - c[i - h]) / na
        below = (c[i + h] - c[i]) / nb
        out[i] = np.where((na >= h / 2) & (nb >= h / 2), above - below, np.nan)
    rv = ring_variation(s)
    return out / (rv if np.isfinite(rv) and rv > 0 else 1.0)


def boundary(s: Strip, prior: Optional[np.ndarray] = None, mu: float = MU, search=SEARCH_MM, sign: int = -1,
             half_mm: float = HALF_MM, smooth_deg: float = SMOOTH_DEG, max_jump_mm: float = MAX_JUMP_MM
             ) -> Tuple[np.ndarray, np.ndarray]:
    """The step of one slab (sign -1: darker above, as sapwood over heartwood or a dry band over wetter wood; sign +1:
    lighter above, as wet inner bark over the wood): one depth (mm below the inner bark edge) per column, the cheapest
    closed path through the step map (`bark.solve.solve_closed`, at most max_jump_mm between columns, optionally pulled
    to *prior* by mu per mm). Also the step (ring-variation units, signed as the map) at the path, per column."""
    from wood_seg.annotation.bark.solve import solve_closed

    Z = step_map(s, smooth_deg=smooth_deg, half_mm=half_mm)
    rows = np.nonzero((s.depth >= search[0]) & (s.depth <= search[1]))[0]
    Zs = Z[rows].T                                                     # (N_COLS, K)
    C = np.where(np.isfinite(Zs), np.clip(1.0 - sign * Zs / Z_FULL, 0.0, 1.0), NAN_COST)
    pr = None if prior is None else (np.asarray(prior, float) - s.depth[rows[0]]) / DR
    k = solve_closed(C, max(1, int(round(max_jump_mm / DR))), prior=pr, mu=mu, dt_mm=DR)
    return s.depth[rows[k]], Zs[np.arange(len(k)), k]


def paint(labels: np.ndarray, sp: Sequence[float], centre: np.ndarray, theta: np.ndarray, r_edge: np.ndarray,
          depth_mm: np.ndarray) -> np.ndarray:
    """One slice of the layer: 0 outside what lies under the bark layer, 2 above the step (less than depth_mm(angle)
    below the inner bark edge), 1 below it."""
    out = np.zeros(labels.shape, np.uint8)
    ys, xs = np.nonzero(np.isin(labels, INSIDE))
    if len(ys) == 0:
        return out
    dy, dx = ys * sp[0] - centre[0], xs * sp[1] - centre[1]
    a = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    th = np.asarray(theta, float)
    d = np.interp(a, th, r_edge, period=2 * np.pi) - np.hypot(dy, dx)
    b = np.interp(a, th, depth_mm, period=2 * np.pi)
    out[ys, xs] = np.where(d < b, 2, 1)
    return out


def count_rings(depth: np.ndarray, profile: np.ndarray, to_mm: float, from_mm: float = 0.0) -> Optional[int]:
    """Rings between from_mm and to_mm below the bark edge: maxima of the high-passed grey profile at least
    RING_MIN_MM apart. None where the profile has gaps there."""
    sel = (depth >= from_mm) & (depth <= to_mm)
    p = np.asarray(profile, float)
    if sel.sum() < 4 or np.isnan(p[sel]).mean() > 0.1:
        return None
    q = np.where(np.isnan(p), np.nanmedian(p), p)
    q = ndi.gaussian_filter1d(q, 0.4 / DR) - ndi.uniform_filter1d(q, int(round(RING_HP_MM / DR)), mode="nearest")
    w = max(1, int(round(RING_MIN_MM / DR / 2)))
    peak = (q == ndi.maximum_filter1d(q, 2 * w + 1)) & (q > 0)
    return int((peak & sel).sum())
