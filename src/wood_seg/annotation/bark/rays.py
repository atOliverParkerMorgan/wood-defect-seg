"""Bark thinned where oak's rays show wood above the approved bark/wood line (review 2, 2026-10-25).

The user's review of 2026-10-19 found the bark reaching into darker wood on DUB_4/6/10/12/16: the line sat on the edge
of a darker sapwood band under thin bark (DUB_4: bark 2-5 mm, line 8-12 mm deep), or dipped locally (DUB_6, DUB_12).
Grey level cannot tell that band from bark. Texture can:

- oak's broad rays are bright radial ribbons, about a millimetre wide and centimetres tall along the grain, that run
  through all the wood up to the cambium. Bark has none (its phloem rays are crushed and dilated). In the polar frame
  (rows = depth below the outline, columns = angle) rays are vertical lines;
- so the angular detail of a row (its high-pass along the angle) repeats a few millimetres deeper in wood and not in
  bark: the ray coherence at a depth, the correlation of the angular high-pass RAY_DZ_MM/2 above it with the one
  RAY_DZ_MM/2 below it, over a window of WIN_COLS columns. Centred, so it does not rise above the boundary (a one-sided
  offset rose RAY_DZ_MM early and pulled every line up by about that). Averaging SLAB slices along the log first keeps rays (they are tall) and cuts noise (rings, ring
  onset and grey steps failed at this resolution in single slices, AGENT_NOTES);
- air (cracks, furrows, the gap under lifting bark) is replaced by the row's median before filtering, so a radial
  crack, itself a vertical line, does not read as rays;
- per column, the wood's own coherence is measured REF_MM below the approved line and the bark's in the outer
  BARK_REF_MM under the surface (both smoothed around the log). Where coherence above the midpoint between the two
  (and at least ALPHA of the wood's) continues upwards from the line without a break, that run is wood: the line moves
  up to its top. Only upwards (bark only gets thinner), by at least MIN_TRIM_MM, keeping MIN_BARK_MM of bark, and only
  where the wood's rays are clear (C_MIN) and stand out from the bark's texture (SEP). The move is smoothed along the
  angle and along the log. Checked against the coherence profiles of 9 logs (2026-10-25): around the approved line it
  rises from about 0.1-0.2 to 0.3-0.6 on all of them, so the line is right on average and the overreach is local.

Checked on whole logs (2026-10-26): the ray signal is reliable only where it is strong, so the ray trim corrects
local dips only - columns where the approved line lies at least DIP_MM below its own trend over +-DIP_COLS columns
(the cambium is smooth; DUB_6's bulge), and not above that trend. Two more corrections:

- lifted bark: a tangential air sheet under the surface (at least SHEET_RATIO times as wide as tall, LIFT_MIN_MM or more
  above the line, its top within GAP_DEPTH_MM of the surface) is bark lifting off the wood, and the wood starts right
  under it (AGENT_NOTES). On DUB_4 the line lay 2-5 mm under such sheets, in a darker band of dried wood;
- a ruling per log (`configs/rulings/bark.json`, BARK_RULINGS): bark at most max_bark_mm under the surface, except under a
  lifted sheet. DUB_4: the user's note of 2026-10-25, "the actual bark on this log is on the very very edge";
- single-slice spikes: the cambium is smooth along the log too, so where a slice's line lies DESPIKE_MM or more below
  the median of the SMOOTH_SLICES slices around it, it moves up to that median. DUB_6's "round bulge" (frames 19 and 21)
  was the approved line jumping from about 11 to 22 mm deep in single slices (444, 456, 464) and back.

The approved layer (`bark/layer.nii.gz`, the user's line choices) is not changed; the trimmed layer is written next to
it (`layer_trim.nii.gz`), and `layer_path` returns it when it exists.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.layer import BARK, OUTSIDE, UNTOUCHED, WOOD
from wood_seg.annotation.bark.pipeline import slice_of

N_THETA = 1440            # angular samples (0.25 degrees)
DR = 0.25                 # mm per polar row
UP_MM = 2.0               # rows above the outline
DEPTH_MM = 32.0           # rows below it
SLAB = 3                  # slices averaged on each side along the log
RAY_DZ_MM = 2.0           # coherence between a row and the row this much deeper
WIN_COLS = 31             # columns of the correlation window (about 8 degrees)
HP_COLS = 7               # angular high-pass: minus the running mean over this many columns
AIR_MARGIN_MM = 1.0       # around air (furrows, cracks), rows ...
AIR_MARGIN_COLS = 2       # ... and columns left out of the coherence
REF_MM = (3.0, 10.0)      # the wood's own coherence: this far below the approved line
BARK_REF_MM = (0.5, 2.5)  # the bark's own coherence: this far below the surface
ALPHA = 0.75              # wood is at least this fraction of the wood's own coherence
C_MIN = 0.25              # columns whose wood coherence is lower: rays too faint to judge
SEP = 0.12                # and the wood's coherence exceeds the bark's by at least this
GAP_MM = 0.75             # a run of wood may have breaks this long
MIN_TRIM_MM = 1.5         # smaller moves are left alone
MIN_BARK_MM = 1.0         # bark kept under the outline at least
SMOOTH_COLS = 21          # median of the move along the angle (about 5 degrees)
DIP_MM = 2.0              # the ray trim corrects the line only where it dips this far below its trend ...
DIP_COLS = 40             # ... the median over this many columns on each side (10 degrees)
SHEET_RATIO = 2.0         # a lifted sheet is at least this many times as wide as tall ...
SHEET_MIN_MM = 5.0        # ... and this wide
LIFT_MIN_MM = 1.5         # and lies at least this far above the line
GAP_DEPTH_MM = 15.0       # with its top this close under the surface
DESPIKE_MM = 3.0          # a slice's line this far below the median of the slices around it is a spike
BARK_RULINGS = Path(__file__).resolve().parents[4] / "configs" / "rulings" / "bark.json"
SMOOTH_SLICES = 11        # and along the log
PARAMS = {k: v for k, v in dict(N_THETA=N_THETA, DR=DR, SLAB=SLAB, RAY_DZ_MM=RAY_DZ_MM, WIN_COLS=WIN_COLS,
                                 HP_COLS=HP_COLS, REF_MM=REF_MM, BARK_REF_MM=BARK_REF_MM, ALPHA=ALPHA, C_MIN=C_MIN,
                                 SEP=SEP, GAP_MM=GAP_MM,
                                 MIN_TRIM_MM=MIN_TRIM_MM, MIN_BARK_MM=MIN_BARK_MM, SMOOTH_COLS=SMOOTH_COLS,
                                 SMOOTH_SLICES=SMOOTH_SLICES, DIP_MM=DIP_MM, DIP_COLS=DIP_COLS,
                                 SHEET_RATIO=SHEET_RATIO, SHEET_MIN_MM=SHEET_MIN_MM, LIFT_MIN_MM=LIFT_MIN_MM,
                                 GAP_DEPTH_MM=GAP_DEPTH_MM, DESPIKE_MM=DESPIKE_MM).items()}


def layer_path(bark_dir: Path) -> Path:
    """The layer the labels use: the trimmed one when it exists, else the approved one."""
    p = Path(bark_dir) / "layer_trim.nii.gz"
    return p if p.exists() else Path(bark_dir) / "layer.nii.gz"


def polar_frame(inside: np.ndarray, sp: Sequence[float]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(centre (voxels), angles, outline radius in mm per angle) of one cross-section's log mask."""
    if inside.sum() < 100:
        return None
    c = np.array(ndi.center_of_mass(inside))
    th = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    rmax = float(np.hypot(*(np.array(inside.shape) * np.asarray(sp))))
    rr = np.arange(0.0, rmax, DR)
    yy = c[0] + np.outer(np.sin(th), rr) / sp[0]
    xx = c[1] + np.outer(np.cos(th), rr) / sp[1]
    hit = ndi.map_coordinates(inside.astype(np.float32), [yy, xx], order=0, cval=0) > 0.5
    last = np.where(hit.any(axis=1), hit.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1), 0)
    rs = ndi.median_filter(rr[last], 9, mode="wrap")
    return c, th, rs


def unwrap(img: np.ndarray, c: np.ndarray, th: np.ndarray, rs: np.ndarray, sp: Sequence[float], order: int = 1):
    """Rows from UP_MM above the outline to DEPTH_MM below it, DR apart: (depth per row in mm, image)."""
    dep = np.arange(-UP_MM, DEPTH_MM, DR)
    R = rs[None, :] - dep[:, None]
    yy = c[0] + np.sin(th)[None, :] * R / sp[0]
    xx = c[1] + np.cos(th)[None, :] * R / sp[1]
    return dep, ndi.map_coordinates(np.asarray(img, np.float32), [yy, xx], order=order, cval=0)


def coherence(P: np.ndarray, air: np.ndarray) -> np.ndarray:
    """Ray coherence per (row, column): the correlation of the angular high-pass RAY_DZ_MM/2 above with the one
    RAY_DZ_MM/2 below, over WIN_COLS columns; NaN near the image's top and bottom. *air* pixels take their row's
    median."""
    A = np.array(P, np.float32, copy=True)
    # the partial-volume walls of furrows and cracks are vertical lines too: take AIR_MARGIN_MM around air out as well
    air = ndi.binary_dilation(air, np.ones((2 * int(round(AIR_MARGIN_MM / DR)) + 1, 2 * AIR_MARGIN_COLS + 1), bool))
    if air.any():
        with warnings.catch_warnings():                     # rows that are all air (above the outline)
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(air, np.nan, A), axis=1)
        med = np.where(np.isfinite(med), med, np.nanmedian(A))
        A = np.where(air, med[:, None], A)
    A = ndi.uniform_filter1d(A, max(int(round(1.0 / DR)), 1), axis=0)
    hp = A - ndi.uniform_filter1d(A, HP_COLS, axis=1, mode="wrap")
    h = max(int(round(RAY_DZ_MM / 2 / DR)), 1)
    a, b = hp[:-2 * h], hp[2 * h:]
    f = lambda x: ndi.uniform_filter1d(x, WIN_COLS, axis=1, mode="wrap")
    out = np.full(P.shape, np.nan, np.float32)
    out[h:-h] = f(a * b) / np.sqrt(f(a * a) * f(b * b) + 1e-6)
    return out


def column_trim(C: np.ndarray, dep: np.ndarray, line: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Per column, how far (mm) the line moves up: to the top of the run of wood-like coherence that reaches it.
    *line*, *surface*: the approved line's and the material's first row per column (-1: no bark there)."""
    n_rows, n_cols = C.shape
    r0, r1 = (int(round(m / DR)) for m in REF_MM)
    gap = int(round(GAP_MM / DR))
    keep = int(round(MIN_BARK_MM / DR))
    Cs = np.nan_to_num(ndi.uniform_filter1d(np.nan_to_num(C), 3, axis=0), nan=0.0)
    ref = np.full(n_cols, np.nan)
    for j in np.flatnonzero(line >= 0):
        seg = C[line[j] + r0: line[j] + r1, j]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 8:
            ref[j] = np.median(seg)
    b0, b1 = (int(round(m / DR)) for m in BARK_REF_MM)
    bref = np.full(n_cols, np.nan)
    for j in np.flatnonzero(line >= 0):
        seg = C[surface[j] + b0: min(surface[j] + b1, line[j]), j]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 4:
            bref[j] = np.median(seg)
    ok = np.isfinite(ref)
    if not ok.any():
        return np.zeros(n_cols)
    # both vary slowly around the log: smooth them over about 15 degrees
    def smooth(v):
        good = np.isfinite(v)
        w = ndi.uniform_filter1d(np.where(good, v, 0.0), 61, mode="wrap")
        cnt = ndi.uniform_filter1d(good.astype(float), 61, mode="wrap")
        return np.where(cnt > 0.2, w / np.maximum(cnt, 1e-6), np.nan)
    ref, bref = smooth(ref), smooth(bref)
    out = np.zeros(n_cols)
    for j in np.flatnonzero(line >= 0):
        if not np.isfinite(ref[j]) or ref[j] < C_MIN or not np.isfinite(bref[j]) or ref[j] - bref[j] < SEP:
            continue
        thr = max(ALPHA * ref[j], 0.5 * (ref[j] + bref[j]))
        top = line[j]
        miss = 0
        k = line[j] - 1
        stop = max(surface[j] + keep, 0)
        while k >= stop:
            if Cs[k, j] >= thr:
                top, miss = k, 0
            else:
                miss += 1
                if miss > gap:
                    break
            k -= 1
        out[j] = (line[j] - top) * DR
    return out


def read_ruling(case: str, path: Path = BARK_RULINGS) -> Optional[float]:
    """The ruling's max_bark_mm for *case*, or None."""
    import json

    p = Path(path)
    if not p.exists():
        return None
    r = json.loads(p.read_text()).get("logs", {}).get(case)
    return float(r["max_bark_mm"]) if r and "max_bark_mm" in r else None


def lifted_sheets(mat: np.ndarray, surface: np.ndarray, line: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Per column, the row just under the deepest lifted-bark air sheet above the line (module doc); -1 where none."""
    n_rows, n_cols = mat.shape
    air = ~mat
    air &= np.arange(n_rows)[:, None] > surface[None, :] + 1
    lab, n = ndi.label(air)
    out = np.full(n_cols, -1, int)
    if not n:
        return out
    arc = 2 * np.pi * np.maximum(rs, 1.0) / n_cols                    # mm per column at the outline
    top_lab = set(np.unique(lab[0])) - {0}
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        if o is None or i in top_lab:
            continue
        rows, cols = o
        m = lab[o] == i
        cs = np.arange(cols.start, cols.stop)
        h = (rows.stop - rows.start) * DR
        w = float(arc[cs].mean()) * len(cs)
        if w < SHEET_MIN_MM or w < SHEET_RATIO * h:
            continue
        if (rows.start - surface[cs]).min() * DR > GAP_DEPTH_MM:
            continue
        has = m.any(axis=0)
        bottom = rows.start + m.shape[0] - 1 - np.argmax(m[::-1], axis=0)
        for c, b, ok in zip(cs, bottom, has):
            if ok and line[c] >= 0 and b + int(round(LIFT_MIN_MM / DR)) <= line[c]:
                out[c] = max(out[c], b + 2)
    return out


def slice_trim(slab_mean: np.ndarray, layer2d: np.ndarray, sp: Sequence[float], air_thr: float,
               max_bark_mm: Optional[float] = None) -> Optional[dict]:
    """The polar frame of one cross-section and per angle the approved line (mm below the outline) and the raw move:
    the largest of the ray trim on local dips, the lift under air sheets and the log's ruling."""
    if not (layer2d == BARK).any() or (layer2d == UNTOUCHED).all():
        return None
    inside = layer2d != OUTSIDE
    fr = polar_frame(inside & (layer2d != UNTOUCHED), sp)
    if fr is None:
        return None
    c, th, rs = fr
    dep, P = unwrap(slab_mean, c, th, rs, sp)
    _, lay = unwrap(layer2d, c, th, rs, sp, order=0)
    lay = np.rint(lay).astype(np.uint8)
    wood = lay == WOOD
    bark = lay == BARK
    line = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
    has_bark = bark.any(axis=0) & (line > 0)
    line = np.where(has_bark, line, -1)
    mat = P > air_thr
    surface = np.where(mat.any(axis=0), np.argmax(mat, axis=0), 0)
    C = coherence(P, ~mat)
    ray = column_trim(C, dep, line, surface)
    # the ray trim only on local dips of the line, and not above its trend
    lf = np.where(line >= 0, line, np.nan).astype(float)
    good = np.isfinite(lf)
    trend = np.full(lf.shape, np.nan)
    if good.any():
        filled = np.interp(np.arange(len(lf)), np.flatnonzero(good), lf[good], period=len(lf))
        trend = ndi.median_filter(filled, 2 * DIP_COLS + 1, mode="wrap")
    dip = (lf - trend) * DR
    ray = np.where(dip >= DIP_MM, np.minimum(ray, dip), 0.0)
    sheet = lifted_sheets(mat, surface, line, rs)
    lift = np.where((sheet >= 0) & (line >= 0), (line - sheet) * DR, 0.0)
    rule = np.zeros(len(lf))
    if max_bark_mm is not None:
        floor = surface + int(round(max_bark_mm / DR))
        floor = np.where(sheet >= 0, np.maximum(floor, sheet), floor)
        rule = np.where(line >= 0, np.clip((line - floor) * DR, 0.0, None), 0.0)
    move = np.nan_to_num(np.maximum(np.maximum(ray, lift), rule))
    return {"c": c, "th": th, "rs": rs, "line_mm": np.where(line >= 0, dep[np.maximum(line, 0)], np.nan), "move": move,
            "parts": {"ray": float((ray > 0).sum()), "lift": float((lift > 0).sum()), "rule": float((rule > 0).sum())}}


def trim_layer(ct: np.ndarray, layer: np.ndarray, axis: int, zooms: Sequence[float], air_thr: float,
               zs: Optional[Sequence[int]] = None, max_bark_mm: Optional[float] = None
               ) -> Tuple[np.ndarray, Dict[str, float]]:
    """The layer with Bark turned Wood where the rays show wood above the line (module doc), and what moved."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = ct.shape[axis]
    zs = list(range(n)) if zs is None else list(zs)
    per: Dict[int, dict] = {}
    for z in zs:
        L = np.asarray(slice_of(layer, axis, z))
        if not (L == BARK).any():
            continue
        lo, hi = max(z - SLAB, 0), min(z + SLAB + 1, n)
        slab = np.mean([np.asarray(slice_of(ct, axis, k), np.float32) for k in range(lo, hi)], axis=0)
        r = slice_trim(slab, L, sp, air_thr, max_bark_mm)
        if r is not None:
            per[z] = r
    out = np.array(layer, np.uint8, copy=True)
    stats = {"slices": len(per), "moved_cols": 0, "cols": 0, "mean_move_mm": 0.0, "bark_to_wood_vox": 0,
             "raw_cols": {k: int(sum(per[z]["parts"][k] for z in per)) for k in ("ray", "lift", "rule")},
             "max_bark_mm": max_bark_mm}
    if not per:
        return out, stats
    keys = sorted(per)
    M = np.stack([per[z]["move"] for z in keys])                       # slices x angles
    M = ndi.median_filter(M, size=(1, SMOOTH_COLS), mode="wrap")
    M = ndi.median_filter(M, size=(min(SMOOTH_SLICES, len(keys)), 1), mode="nearest")
    M = np.where(M >= MIN_TRIM_MM, M, 0.0)
    # single-slice spikes of the approved line: up to the median of the slices around it
    Lm = np.stack([per[z]["line_mm"] for z in keys])
    k = min(SMOOTH_SLICES, len(keys)) // 2
    if k:
        padded = np.pad(Lm, ((k, k), (0, 0)), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded, 2 * k + 1, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            zmed = np.nanmedian(win, axis=-1)
        spike = np.nan_to_num(Lm - zmed)
        spike = np.where(spike >= DESPIKE_MM, spike, 0.0)
        spike = ndi.median_filter(spike, size=(1, 9), mode="wrap")
        stats["despiked_cols"] = int((spike > 0).sum())
        M = np.maximum(M, spike)
    moved = []
    for i, z in enumerate(keys):
        r = per[z]
        new_line = r["line_mm"] - M[i]
        if not np.any(M[i] > 0):
            continue
        L = slice_of(out, axis, z)
        rows, cols = np.nonzero(L == BARK)
        if not rows.size:
            continue
        dy, dx = (rows - r["c"][0]) * sp[0], (cols - r["c"][1]) * sp[1]
        ang = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        j = np.rint(ang / (2 * np.pi) * N_THETA).astype(int) % N_THETA
        depth = r["rs"][j] - np.hypot(dy, dx)
        go = (M[i][j] > 0) & np.isfinite(new_line[j]) & (depth >= new_line[j])
        L[rows[go], cols[go]] = WOOD
        stats["bark_to_wood_vox"] += int(go.sum())
        moved.append(M[i][M[i] > 0])
    stats["cols"] = int(np.isfinite(np.stack([per[z]["line_mm"] for z in keys])).sum())
    stats["moved_cols"] = int(sum(len(m) for m in moved))
    stats["mean_move_mm"] = float(np.mean(np.concatenate(moved))) if moved else 0.0
    return out, stats
