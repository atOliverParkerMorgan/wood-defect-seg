"""The approved bark layer refined after the user's pins (review 2, 2026-10-26/27).

The user pinned 504 spots on the labels of 2026-10-26. On the bark they said three things, each on many logs:

- bark missing where it is plainly there (175 pins "Healthy wood -> Bark", DUB_18/36/40/23/17/39/30/35/31/29...): the
  layer has no-bark stretches between bark segments; at 104 of those pins both candidate lines (D and the models' A)
  had said "no bark". A layer of bark covers the log; a stretch without it between bark on both sides is a gap;
- bark too deep (56 pins "Bark -> Healthy wood", plus "Healthy wood bark issues with dark wood" on DUB_16): on the logs
  with a dark, dried band under the bark (DUB_14/16/17/18/22/23/36/40) the approved line D sits 11-17 mm deep, at the
  bottom of the dark band; the user calls the band wood. The bark is the bright outer layer: it ends where the grey
  drops into the band, 2-6 mm under the surface (the models' line A agreed there). Elsewhere the line bulges deeper
  than its neighbours (DUB_10/12/36), and bark lies along flat sawn faces (DUB_28);
- the ray trim of 2026-10-26 cut rectangular notches into real bark (13 pins on DUB_10/15/35/39/30/...): air between
  two bark plates is not bark lifting off, and the ray texture is too noisy to move the line. Both are dropped.

Per cross-section, in a polar frame (rows = depth below the smoothed outline, columns = angle, SLAB slices averaged):

1. on the dark-band logs (DARK_BAND), where the outer bark (1-3 mm under the surface) is at least DROP brighter than
   what lies below it, the line moves to where the grey first drops by DROP and stays down for STAY_MM: the bright
   bark over the dark band. A no-bark column with that structure gets bark too;
2. a no-bark run of at most GAP_DEG between bark on both sides is filled with the thickness interpolated from its two
   sides, unless the outline there is straight (a sawn face: the residual of a line fit over FLAT_MM of outline is
   below FLAT_FRAC of what the log's own curvature gives), where the bark goes instead;
3. the inner boundary is the cambium, smooth around the log: where it lies more than BULGE_MM deeper than the median of
   its neighbours over +-BULGE_DEG, it moves up to that median;
4. a ruling per log (configs/rulings/bark.json): bark at most max_bark_mm under the surface (DUB_4, the user's notes);
5. along the log, the line is the median of SMOOTH_SLICES slices (a single slice's spike follows its neighbours: DUB_6's
   bulge), and a column has bark where most of them do.

After the user's pins of 2026-10-28 (review 2, round 3):

- the inner bark is rarely spiky ("bark should rarely have small blobs or lines of healthy wood within it", DUB_14):
  the dark-band step finds the drop column by column, and a column 0.25 degrees wide that finds it early is a radial
  line of wood in the bark. Around the log, the line is the median over +-DESPIKE_DEG (every log), before the bulge step;
- on the logs whose bark ends at a bright stripe of wood (a ruling, `stripe`: DUB_2/29/35/39, the user's ruling of
  2026-10-13 that the stripe is wood), the line was at the stripe's peak, so its outer half was bark ("bark is still
  usually a bit over the correct boundary", DUB_2). Where the grey under the line peaks at least STRIPE_HU above the
  wood's grey (STRIPE_WOOD_MM under the line) within STRIPE_PEAK_MM of it, the line moves up to where the grey first
  rises halfway from the wood's grey to the peak (STRIPE_FRAC), at most STRIPE_UP_MM: on DUB_2's 5,307 pinned columns
  that is within 1 mm of the user's boundary on 59 % of them (the line before: 21 %);
- the user's drawn bark and wood (`hints`, from `annotation.pins.layer_hints`: a pin's lines and filled areas of class
  Bark or Healthy wood, over its slice and half the page's frame spacing each way) move the line where they are, last:
  a wood area or line ends the bark at its top (no bark where it reaches the surface), a bark area takes the bark down to
  its bottom, a bark line is the boundary (DUB_14's drawn line; DUB_4's "this slightly disconnected part is the only
  bark"), at its deepest crossing of the column (DUB_10 #16: a line drawn round a band of bark); the drawn voxels
  themselves keep their class (HINT_MARGIN_MM). The drawing is imprecise, so the moved stretch is the median over +-HINT_SMOOTH columns. The drawings
  of one column are read together, not in the order they were made (DUB_2 frame 36: a bark area drawn after a wood area
  reached into it and took half of it): the bark goes at least down to the bark areas and the wood starts no lower than
  the wood's top; where the user's outlines overlap, the line is halfway through the overlap.

The approved layer (`bark/layer.nii.gz`, the user's line choices of 2026-10-11) is not changed; the refined layer is
written next to it (`layer_refined.nii.gz`), and `layer_path` returns it when it exists.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.layer import BARK, OUTSIDE, UNTOUCHED, WOOD
from wood_seg.annotation.bark.pipeline import slice_of

N_THETA = 1440            # angular samples (0.25 degrees)
DR = 0.25                 # mm per polar row
UP_MM = 3.0               # rows above the smoothed outline
DEPTH_MM = 32.0           # rows below it
SLAB = 3                  # slices averaged on each side along the log
DARK_BAND = frozenset({"DUB_14", "DUB_16", "DUB_17", "DUB_18", "DUB_22", "DUB_23", "DUB_36", "DUB_40"})
BARK_REF_MM = (1.0, 3.0)  # the outer bark's grey: this far under the surface
DROP = 70.0               # the band is this much darker than the outer bark (CT units)
STAY_MM = 2.0             # and stays down this long
BAND_SEARCH_MM = (1.5, 16.0)
GAP_DEG = 90.0            # no-bark runs up to this wide between bark are gaps
SIDE_COLS = 12            # a gap's sides: the bark thickness over this many columns past each edge
FLAT_MM = 40.0            # outline length of the straightness test
FLAT_FRAC = 0.35          # a sawn face deviates from a line less than this fraction of what the log's curvature gives
BULGE_DEG = 10.0
BULGE_MM = 2.5
SMOOTH_SLICES = 7
MIN_BARK_MM = 0.75
DESPIKE_DEG = 2.0
STRIPE_HU = 80.0
STRIPE_PEAK_MM = 2.5
STRIPE_WOOD_MM = (3.0, 8.0)
STRIPE_FRAC = 0.5
STRIPE_UP_MM = 4.0
STRIPE_SMOOTH = 3         # columns each way the image is averaged over for the stripe step
HINT_SMOOTH = 4
HINT_MARGIN_MM = 0.5
RULINGS = Path(__file__).resolve().parents[4] / "configs" / "rulings" / "bark.json"
PARAMS = dict(N_THETA=N_THETA, DR=DR, SLAB=SLAB, DARK_BAND=sorted(DARK_BAND), BARK_REF_MM=BARK_REF_MM, DROP=DROP,
              STAY_MM=STAY_MM, BAND_SEARCH_MM=BAND_SEARCH_MM, GAP_DEG=GAP_DEG, SIDE_COLS=SIDE_COLS, FLAT_MM=FLAT_MM, FLAT_FRAC=FLAT_FRAC,
              BULGE_DEG=BULGE_DEG, BULGE_MM=BULGE_MM, SMOOTH_SLICES=SMOOTH_SLICES, MIN_BARK_MM=MIN_BARK_MM,
              DESPIKE_DEG=DESPIKE_DEG, STRIPE_HU=STRIPE_HU, STRIPE_PEAK_MM=STRIPE_PEAK_MM, STRIPE_WOOD_MM=STRIPE_WOOD_MM,
              STRIPE_FRAC=STRIPE_FRAC, STRIPE_UP_MM=STRIPE_UP_MM, STRIPE_SMOOTH=STRIPE_SMOOTH, HINT_SMOOTH=HINT_SMOOTH,
              HINT_MARGIN_MM=HINT_MARGIN_MM)
REFINED = "layer_refined.nii.gz"


def layer_path(bark_dir: Path) -> Path:
    """The layer the labels use: the refined one when it exists, else the approved one."""
    p = Path(bark_dir) / REFINED
    return p if p.exists() else Path(bark_dir) / "layer.nii.gz"


def read_ruling(case: str, path: Path = RULINGS) -> Optional[float]:
    """The ruling's max_bark_mm for *case*, or None."""
    p = Path(path)
    if not p.exists():
        return None
    r = json.loads(p.read_text()).get("logs", {}).get(case)
    return float(r["max_bark_mm"]) if r and "max_bark_mm" in r else None


def read_stripe(case: str, path: Path = RULINGS) -> bool:
    """Whether the ruling says *case*'s bark ends at a bright stripe of wood."""
    p = Path(path)
    if not p.exists():
        return False
    return bool((json.loads(p.read_text()).get("logs", {}).get(case) or {}).get("stripe"))


def _nanmedian_wrap(v: np.ndarray, w: int) -> np.ndarray:
    """The median of the finite values over +-w around each column of a circular row (NaN where there are none)."""
    pad = np.concatenate([v[-w:], v, v[:w]])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(win, axis=1)


def stripe_line(P: np.ndarray, dep: np.ndarray, surf: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Per column, the line moved up to the stripe's outer edge (module doc); the line where there is no stripe."""
    v = ndi.uniform_filter1d(P, 2 * STRIPE_SMOOTH + 1, axis=1, mode="wrap")
    out = line.copy()
    for j in np.flatnonzero(np.isfinite(line) & (surf >= 0)):
        s, w = int(surf[j]) + int(round(0.5 / DR)), int(np.searchsorted(dep, line[j]))
        wood = (dep >= line[j] + STRIPE_WOOD_MM[0]) & (dep <= line[j] + STRIPE_WOOD_MM[1])
        stop = min(w + int(round(STRIPE_PEAK_MM / DR)) + 1, P.shape[0])
        if not wood.any() or stop <= s + 1:
            continue
        W = float(np.median(v[wood, j]))
        seg = v[s:stop, j]
        k = int(np.argmax(seg))
        if seg[k] - W < STRIPE_HU or abs(dep[s + k] - line[j]) > STRIPE_PEAK_MM:
            continue
        up = np.flatnonzero(seg[:k + 1] >= W + STRIPE_FRAC * (seg[k] - W))
        if up.size:
            out[j] = max(dep[s + up[0]], line[j] - STRIPE_UP_MM)
    return out


def apply_hints(line: np.ndarray, has: np.ndarray, surf_mm: np.ndarray, dep: np.ndarray, hint_polar,
                cleared: Optional[np.ndarray] = None) -> int:
    """The user's drawn bark and wood (module doc) on the line, in place; the columns moved. *hint_polar*: per hint
    (class, fill, mask unwrapped like the image). *cleared* marks the columns a wood area or line left without bark:
    there the loose bark beyond the smoothed outline goes too."""
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD

    n = len(line)
    lo = np.full(n, -np.inf)            # bark at least down to here (the bottom of the bark areas)
    hi = np.full(n, np.inf)             # wood from here (the top of the wood areas and lines)
    at = np.full(n, np.nan)             # the bark lines: the boundary
    for T, fill, A in hint_polar:
        for j in np.flatnonzero(A.any(axis=0)):
            rows = np.flatnonzero(A[:, j])
            if not np.isfinite(surf_mm[j]):
                continue
            if T == P_WOOD:                 # the drawn voxels themselves are wood
                hi[j] = min(hi[j], dep[rows[0]] - HINT_MARGIN_MM)
            elif T == P_BARK and fill:
                if dep[rows[-1]] > surf_mm[j]:
                    lo[j] = max(lo[j], dep[rows[-1]])
            elif T == P_BARK:               # down to the line, its own voxels too (a loop round a band: its inner side)
                d = float(dep[rows[-1]]) + HINT_MARGIN_MM
                if d > surf_mm[j]:
                    at[j] = d if np.isnan(at[j]) else max(at[j], d)
    moved = np.zeros(n, bool)
    for j in np.flatnonzero(np.isfinite(lo) | np.isfinite(hi) | np.isfinite(at)):
        base = at[j] if np.isfinite(at[j]) else line[j] if has[j] else lo[j]
        if not np.isfinite(base):
            continue                    # a wood area where there is no bark: nothing to move
        bark = max(lo[j], at[j]) if np.isfinite(at[j]) else lo[j]
        new = 0.5 * (bark + hi[j]) if bark > hi[j] else float(np.clip(base, lo[j], hi[j]))
        if not np.isfinite(bark) and new >= hi[j] and new <= surf_mm[j] + MIN_BARK_MM:
            if has[j]:                  # the wood reaches the surface: no bark here, nor loose bark beyond
                has[j], line[j], moved[j] = False, np.nan, True
                if cleared is not None:
                    cleared[j] = True
            continue
        if not has[j] or abs(new - line[j]) > 1e-6:
            line[j], has[j], moved[j] = new, True, True
    if moved.any():
        # the stretch the user drew, smoothed (an imprecise hand); columns left without bark stay so
        sm = _nanmedian_wrap(np.where(has, line, np.nan), HINT_SMOOTH)
        idx = np.flatnonzero(ndi.binary_dilation(moved, iterations=HINT_SMOOTH) & has & np.isfinite(sm))
        line[idx] = sm[idx]
    return int(moved.sum())


def polar_frame(inside: np.ndarray, sp: Sequence[float]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(centre (voxels), angles, outline radius in mm per angle, median-filtered over 2 degrees) of a log mask."""
    if inside.sum() < 100:
        return None
    c = np.array(ndi.center_of_mass(inside))
    th = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    rr = np.arange(0.0, float(np.hypot(*(np.array(inside.shape) * np.asarray(sp)))), DR)
    yy = c[0] + np.outer(np.sin(th), rr) / sp[0]
    xx = c[1] + np.outer(np.cos(th), rr) / sp[1]
    hit = ndi.map_coordinates(inside.astype(np.float32), [yy, xx], order=0, cval=0) > 0.5
    last = np.where(hit.any(axis=1), hit.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1), 0)
    return c, th, ndi.median_filter(rr[last], 9, mode="wrap")


def unwrap(img: np.ndarray, c, th, rs, sp, order: int = 1):
    """Rows from UP_MM above the outline to DEPTH_MM below it, DR apart: (depth per row in mm, image)."""
    dep = np.arange(-UP_MM, DEPTH_MM, DR)
    R = rs[None, :] - dep[:, None]
    yy = c[0] + np.sin(th)[None, :] * R / sp[0]
    xx = c[1] + np.cos(th)[None, :] * R / sp[1]
    return dep, ndi.map_coordinates(np.asarray(img, np.float32), [yy, xx], order=order, cval=0)


def band_depth(P: np.ndarray, surf: np.ndarray) -> np.ndarray:
    """Per column, the depth row where bright outer bark drops into a darker band (module doc, step 1); -1 if none."""
    v = ndi.uniform_filter1d(P, int(round(1.0 / DR)), axis=0)
    out = np.full(P.shape[1], -1, int)
    b0, b1 = (int(round(m / DR)) for m in BARK_REF_MM)
    s0, s1 = (int(round(m / DR)) for m in BAND_SEARCH_MM)
    stay = int(round(STAY_MM / DR))
    for j in range(P.shape[1]):
        s = int(surf[j])
        if s < 0 or s + s1 + stay >= P.shape[0]:
            continue
        ref = float(np.median(v[s + b0:s + b1, j]))
        low = v[s + s0:s + s1 + stay, j] < ref - DROP
        run = ndi.minimum_filter1d(low.astype(np.uint8), stay, origin=-(stay // 2)) > 0
        k = np.flatnonzero(run[: s1 - s0])
        if k.size:
            out[j] = s + s0 + int(k[0])
    return out


def straight(rs: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Per column, whether the outline is straight over FLAT_MM around it (a sawn face)."""
    x, y = rs * np.cos(th), rs * np.sin(th)
    n = len(rs)
    R = float(np.median(rs))
    arc = 2 * np.pi * R / n
    w = max(int(round(FLAT_MM / 2 / max(arc, 1e-3))), 3)
    # sd of a circular arc of length L about its chord line: L^2 / (2R) * sqrt(1/80 - 1/144)
    limit = FLAT_FRAC * FLAT_MM ** 2 / (2 * max(R, 1.0)) * 0.0745
    out = np.zeros(n, bool)
    for j in range(0, n, 4):
        idx = np.arange(j - w, j + w + 1) % n
        pts = np.stack([x[idx], y[idx]], 1)
        pts = pts - pts.mean(0)
        sd = np.sqrt(np.linalg.eigvalsh(np.cov(pts.T))[0])
        out[j:j + 4] = sd < limit
    return out


def _runs(mask: np.ndarray):
    """Circular runs of True: list of index arrays."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    start = int(np.flatnonzero(~mask)[0])
    m = np.roll(mask, -start)
    lab, k = ndi.label(m)
    return [(np.flatnonzero(lab == i) + start) % n for i in range(1, k + 1)]


def refine_slice(slab: np.ndarray, layer2d: np.ndarray, sp, air_thr: float, dark_band: bool,
                 max_bark_mm: Optional[float], stripe: bool = False, hints: Sequence = ()) -> Optional[dict]:
    """Polar frame and per angle the refined line (mm below the smoothed outline; NaN: no bark) of one cross-section.
    *hints*: the user's drawn bark and wood on this slice, (class, fill, 2-D mask)."""
    if (layer2d == UNTOUCHED).all() or not (layer2d != OUTSIDE).any():
        return None
    fr = polar_frame((layer2d != OUTSIDE) & (layer2d != UNTOUCHED), sp)
    if fr is None:
        return None
    c, th, rs = fr
    dep, P = unwrap(slab, c, th, rs, sp)
    _, lay = unwrap(layer2d, c, th, rs, sp, order=0)
    lay = np.rint(lay).astype(np.uint8)
    mat = (P > air_thr) & (lay != OUTSIDE)
    surf = np.where(mat.any(axis=0), np.argmax(mat, axis=0), -1)
    wood = lay == WOOD
    first_wood = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
    has = (lay == BARK).any(axis=0) & (first_wood > 0)
    line = np.where(has, dep[np.maximum(first_wood, 0)], np.nan)
    surf_mm = np.where(surf >= 0, dep[np.maximum(surf, 0)], np.nan)
    stats = {"band": 0, "gap": 0, "flat": 0, "bulge": 0, "ruling": 0, "despike": 0, "stripe": 0, "hint": 0}
    if dark_band:
        b = band_depth(P, surf)
        ok = b > 0
        stats["band"] = int(ok.sum())
        line = np.where(ok, dep[np.maximum(b, 0)], line)
        has = has | ok
    flat = straight(rs, th) & np.isfinite(surf_mm)
    stats["flat"] = int((flat & has).sum())
    has = has & ~flat
    line = np.where(has, line, np.nan)
    thick = line - surf_mm
    gap_cols = int(round(GAP_DEG / 360.0 * N_THETA))
    if has.any() and not has.all():
        for run in _runs(~has):
            if len(run) > gap_cols or flat[run].any():
                continue
            # each side's thickness: the median of a few columns past the edge (the edge column cuts the gap's
            # boundary at a slant and reads a sliver)
            lv = thick[(run[0] - np.arange(3, 3 + SIDE_COLS)) % N_THETA]
            rv = thick[(run[-1] + np.arange(3, 3 + SIDE_COLS)) % N_THETA]
            if np.isfinite(lv).sum() < SIDE_COLS // 2 or np.isfinite(rv).sum() < SIDE_COLS // 2:
                continue
            tl, tr = float(np.nanmedian(lv)), float(np.nanmedian(rv))
            t = np.linspace(0, 1, len(run) + 2)[1:-1]
            fill = (1 - t) * tl + t * tr
            ok = np.isfinite(surf_mm[run])
            line[run[ok]] = surf_mm[run[ok]] + fill[ok]
            has[run[ok]] = True
            stats["gap"] += int(ok.sum())
    # the inner bark is rarely spiky: around the log the line is the median of its neighbours where there is bark
    if has.sum() > 10:
        w = int(round(DESPIKE_DEG / 360.0 * N_THETA))
        sm = _nanmedian_wrap(np.where(has, line, np.nan), w)       # depth under the smoothed outline, not the bumps
        ok = has & np.isfinite(sm)
        stats["despike"] = int((ok & (np.abs(sm - line) >= DR)).sum())
        line = np.where(ok, sm, line)
    # the cambium is smooth: no bulge deeper than its neighbours
    if has.sum() > 10:
        r_in = np.where(has, rs - line, np.nan)
        good = np.isfinite(r_in)
        filled = np.interp(np.arange(N_THETA), np.flatnonzero(good), r_in[good], period=N_THETA)
        trend = ndi.median_filter(filled, 2 * int(round(BULGE_DEG / 360.0 * N_THETA)) + 1, mode="wrap")
        bulge = good & (r_in < trend - BULGE_MM)
        line[bulge] = rs[bulge] - trend[bulge]
        stats["bulge"] = int(bulge.sum())
    if max_bark_mm is not None:
        cap = surf_mm + max_bark_mm
        over = has & np.isfinite(cap) & (line > cap)
        line[over] = cap[over]
        stats["ruling"] = int(over.sum())
    if stripe:
        new = stripe_line(P, dep, surf, np.where(has, line, np.nan))
        moved = has & np.isfinite(new) & (new < line - DR / 2)
        stats["stripe"] = int(moved.sum())
        line = np.where(moved, new, line)
    cleared = np.zeros(N_THETA, bool)
    if len(hints):
        polar = []
        for T, fill, m in hints:
            _, A = unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)
            polar.append((T, fill, A > 0))
        stats["hint"] = apply_hints(line, has, surf_mm, dep, polar, cleared)
    line = np.where(has, np.maximum(line, surf_mm + MIN_BARK_MM), np.nan)
    return {"c": c, "th": th, "rs": rs, "line": line, "stats": stats, "cleared": cleared}


def refine_layer(ct: np.ndarray, layer: np.ndarray, axis: int, zooms: Sequence[float], air_thr: float,
                 case: str = "", max_bark_mm: Optional[float] = None, stripe: bool = False,
                 hints: Optional[Dict[int, list]] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """The layer with the refined bark (module doc) and what each step did. *hints*: {slice: [(class, fill, xs, ys)]},
    the user's drawn bark and wood (`annotation.pins.layer_hints`)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = ct.shape[axis]
    hints = hints or {}
    per: Dict[int, dict] = {}
    for z in range(n):
        L = np.asarray(slice_of(layer, axis, z))
        if (L == UNTOUCHED).all() or not (L != OUTSIDE).any():
            continue
        lo, hi = max(z - SLAB, 0), min(z + SLAB + 1, n)
        slab = np.mean([np.asarray(slice_of(ct, axis, k), np.float32) for k in range(lo, hi)], axis=0)
        hz = []
        for T, fill, xs, ys in hints.get(z, ()):
            m = np.zeros(L.shape, bool)
            ok = (xs >= 0) & (ys >= 0) & (xs < m.shape[0]) & (ys < m.shape[1])
            m[xs[ok], ys[ok]] = True
            hz.append((T, fill, m))
        r = refine_slice(slab, L, sp, air_thr, case in DARK_BAND, max_bark_mm, stripe=stripe, hints=hz)
        if r is not None:
            per[z] = r
    out = np.array(layer, np.uint8, copy=True)
    stats: Dict[str, object] = {"slices": len(per), "to_bark": 0, "to_wood": 0,
                                "steps": {k: int(sum(per[z]["stats"][k] for z in per))
                                          for k in ("band", "gap", "flat", "bulge", "ruling", "despike", "stripe",
                                                    "hint")}}
    if not per:
        return out, stats
    keys = sorted(per)
    Lm = np.stack([per[z]["line"] for z in keys])                     # slices x angles, NaN = no bark
    k = min(SMOOTH_SLICES, len(keys)) // 2
    if k:
        pad = np.pad(Lm, ((k, k), (0, 0)), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1, axis=0)
        has = np.isfinite(win).mean(axis=-1) > 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            Lm = np.where(has, np.nanmedian(win, axis=-1), np.nan)
    for i, z in enumerate(keys):
        r = per[z]
        line = Lm[i]
        L = slice_of(out, axis, z)
        rows, cols = np.nonzero((L == WOOD) | (L == BARK))
        if not rows.size:
            continue
        dy, dx = (rows - r["c"][0]) * sp[0], (cols - r["c"][1]) * sp[1]
        j = np.rint(np.mod(np.arctan2(dy, dx), 2 * np.pi) / (2 * np.pi) * N_THETA).astype(int) % N_THETA
        depth = r["rs"][j] - np.hypot(dy, dx)
        was = L[rows, cols]
        # loose bark beyond the smoothed outline stays bark where the column has none
        bark = (np.isfinite(line[j]) & (depth <= line[j])) | ((depth < 0) & (was == BARK) & ~r["cleared"][j])
        stats["to_bark"] += int((bark & (was == WOOD)).sum())
        stats["to_wood"] += int((~bark & (was == BARK)).sum())
        L[rows, cols] = np.where(bark, BARK, WOOD)
    return out, stats
