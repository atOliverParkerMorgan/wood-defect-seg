"""Candidate D: the bark/wood boundary as a smooth curve under the bark, found in a polar frame.

Physics this rests on (2026-10-11, DUB_14/22 against dub_11/dub_5):

- the boundary is the cambium, which is parallel to the growth rings and smooth at the scale of
  the bark's furrows; the outer surface of furrowed oak bark is not. So the boundary is solved as
  one depth per angle below a heavily smoothed copy of the outline (rings run nearly level there),
  not as a depth below the bumpy outline;
- bark furrows end inside the bark, so the boundary lies under every furrow bottom near it, and
  under air sheets between loose bark and wood. Notches deeper than CRACK_MM are cracks;
- bark and outer wood differ in grey level, in either direction (bright bark over dried, dark
  sapwood on DUB_14; dark bark over wood on dub_5), so the boundary sits on a grey step of either
  polarity. Of several steps the shallowest clear one is preferred: the next one down is usually
  sapwood/heartwood;
- a rough (furrowed) surface means bark is there. A smooth surface does not mean bare wood (bark
  can be smooth), so there the models' opinion decides how cheap "no bark" is.

Known limit: bark with an inner layer that looks like wood in grey level (dub_11: the boundary is
where rings begin, ~5 mm under the first step) gets a boundary at the first step. Candidate A
(the models) is right there; the per-log default choice exists for such logs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark import solve

N_COLS = 720              # angular samples (0.5 degrees)
N_HARM = 12               # harmonics kept in the smooth reference (features > ~1/12 of the circumference)
DR = 0.25                 # mm per row of the polar image
MAX_BARK_MM = 22.0        # deepest boundary considered, below the local surface
HALF_MM = 3.0             # grey means compared on each side of a step
CRACK_MM = 12.0           # notches deeper than this below the ridge line are cracks, not furrows
GAP_DEPTH_MM = 15.0       # air sheets whose top is within this of the ridge line: bark lifting off
ROUGH_MM = 0.45           # mean |surface - its running mean| above this: furrowed bark
LAM = 0.06                # cost per mm below the surface: the shallowest clear step wins
STEP_CAP = 3.0            # a column's strongest step (in wood IQRs) is scaled down to this: no step proves bark alone
GAP_EVIDENCE = -3.0       # cost of the boundary right under an air sheet: wood starts there
JUMP = 1.5                # cost of bark starting or ending
NO_BARK = {"rough": 2.0, "smooth_models_bark": -0.3, "smooth": -2.5}   # cost of "no bark" by surface


@dataclass
class Frame:
    centre: np.ndarray        # (2,) mm
    theta: np.ndarray         # N_COLS angles (rad), row direction = sin, column = cos
    rref: np.ndarray          # smooth reference radius (mm) per angle
    rsurf: np.ndarray         # outline radius (mm) per angle


@dataclass
class PolarBoundary:
    frame: Frame
    radius: np.ndarray        # boundary radius (mm) per angle; meaningless where not has_bark
    has_bark: np.ndarray      # bool per angle


def _wrap_interp(theta, th, val):
    o = np.argsort(th)
    return np.interp(theta, th[o], val[o], period=2 * np.pi)


def frame(outline: np.ndarray, sp: Sequence[float], n_harm: int = N_HARM) -> Frame:
    pts = np.asarray(outline, float) * np.asarray(sp, float)
    c = pts.mean(axis=0)
    d = pts - c
    th = np.arctan2(d[:, 0], d[:, 1]) % (2 * np.pi)
    theta = np.linspace(0, 2 * np.pi, N_COLS, endpoint=False)
    rr = _wrap_interp(theta, th, np.hypot(d[:, 0], d[:, 1]))
    F = np.fft.rfft(rr)
    F[n_harm + 1:] = 0
    return Frame(c, theta, np.fft.irfft(F, n=N_COLS), rr)


def unwrap(img: np.ndarray, sp, fr: Frame, up_mm: float, down_mm: float, order: int = 1):
    """Rows from up_mm outside the reference to down_mm inside it, DR apart; returns (offsets mm, image)."""
    off = np.arange(up_mm, -down_mm, -DR)
    R = fr.rref[None, :] + off[:, None]
    yy = (fr.centre[0] + R * np.sin(fr.theta)[None, :]) / sp[0]
    xx = (fr.centre[1] + R * np.cos(fr.theta)[None, :]) / sp[1]
    return off, ndi.map_coordinates(np.asarray(img, np.float32), [yy, xx], order=order, cval=0)


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Row of the first True per column (len(rows) where none)."""
    any_ = mask.any(axis=0)
    return np.where(any_, np.argmax(mask, axis=0), mask.shape[0])


def _air_sheets(air: np.ndarray, depth: np.ndarray, ridge: np.ndarray, arc_mm: float) -> np.ndarray:
    """Per column, the deepest bottom (mm below the reference) of tangential air sheets just under the
    surface: bark lifting off the wood. Radial cracks (taller than wide) do not count."""
    lab, n = ndi.label(air)
    out = np.full(air.shape[1], -np.inf)
    if n == 0:
        return out
    top_labels = set(np.unique(lab[0])) - {0}
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or i in top_labels:
            continue
        rows, cols = sl
        h = (rows.stop - rows.start) * DR
        w = (cols.stop - cols.start) * arc_mm
        if w < 2 * h:
            continue
        m = lab[sl] == i
        cs = np.arange(cols.start, cols.stop)
        top = depth[rows.start]
        if top - ridge[cs].min() > GAP_DEPTH_MM:
            continue
        bottom = np.where(m.any(axis=0), depth[rows.start + m.shape[0] - 1 - np.argmax(m[::-1], axis=0)], -np.inf)
        out[cs] = np.maximum(out[cs], bottom)
    return out


def _step_contrast(G: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """|mean grey in HALF_MM above - mean in HALF_MM below| at every row, material only."""
    h = int(round(HALF_MM / DR))
    w = mat.astype(float)
    z = np.zeros((1, G.shape[1]))
    cG = np.vstack([z, np.cumsum(G * w, axis=0)])
    cw = np.vstack([z, np.cumsum(w, axis=0)])
    k = np.arange(G.shape[0])
    a, b = np.clip(k - h, 0, None), np.clip(k + h, None, G.shape[0])
    na, nb = cw[k] - cw[a], cw[b] - cw[k]
    up = (cG[k] - cG[a]) / np.maximum(na, 1)
    dn = (cG[b] - cG[k]) / np.maximum(nb, 1)
    ok = (na > 0.5 * h) & (nb > 0.8 * h)
    return np.where(ok, np.abs(up - dn), 0.0)


def _nconv(x, w, sig):
    a = ndi.gaussian_filter(x * w, sig, mode=("nearest", "wrap"))
    b = ndi.gaussian_filter(w, sig, mode=("nearest", "wrap"))
    return a / np.maximum(b, 1e-3)


def slice_costs(slab: np.ndarray, thr: float, outline: np.ndarray, sp, model_mm: Optional[np.ndarray] = None):
    """Frame, row depths (mm below the reference) and the (N_COLS x 1 + rows) cost matrix of one slice;
    state 0 is "no bark", state j > 0 a boundary at row j - 1. *model_mm*: the models' bark depth at
    each outline point (decides how cheap "no bark" is on smooth surfaces)."""
    fr = frame(outline, sp)
    up = float(np.max(fr.rsurf - fr.rref)) + 2.0
    down = float(np.max(fr.rref - fr.rsurf)) + MAX_BARK_MM + HALF_MM + 2.0
    off, U = unwrap(slab, sp, fr, up, down)
    U = ndi.gaussian_filter(U, (0.5, 0.7))
    mat = ndi.binary_opening(U > thr, np.ones((2, 2)))
    depth = -off                                              # mm below the reference, per row
    first = _first_true(mat)
    sd = depth[np.minimum(first, len(depth) - 1)]
    smooth = ndi.uniform_filter1d(sd, 13, mode="wrap")
    rough = ndi.uniform_filter1d(np.abs(sd - smooth), 13, mode="wrap")
    ridge = ndi.minimum_filter1d(sd, 13, mode="wrap")
    notch = np.where(sd - ridge < CRACK_MM, sd, ridge)
    arc = 2 * np.pi * float(np.mean(fr.rref)) / N_COLS
    below = depth[:, None] > sd[None, :]
    furrows = ndi.maximum_filter1d(notch, 9, mode="wrap")
    sheets = _air_sheets(~mat & below, depth, ridge, arc)
    G = _nconv(U, mat.astype(float), (0.5 / DR, 1.0))
    deep = mat & (depth[:, None] > sd[None, :] + 25)
    vals = G[deep] if deep.sum() > 100 else G[mat]
    iqr = max(float(np.subtract(*np.percentile(vals, [75, 25]))), 1e-3)
    rel = depth[:, None] - sd[None, :]
    S = _step_contrast(G, mat) / iqr
    S = S * np.minimum(1.0, STEP_CAP / np.maximum(S.max(axis=0, keepdims=True), 1e-6))   # cap, keep the peak
    cb = -S + LAM * rel
    under = np.isfinite(sheets)
    if under.any():
        cols = np.flatnonzero(under)
        rows = np.clip(np.searchsorted(depth, sheets[cols] + DR / 2), 0, len(depth) - 1)
        cb[rows, cols] = np.minimum(cb[rows, cols], GAP_EVIDENCE + LAM * rel[rows, cols])
    bad = ((rel > MAX_BARK_MM) | (rel < solve.MIN_DEPTH_MM) | (depth[:, None] < furrows[None, :] + 1.0)
           | (depth[:, None] < sheets[None, :]))
    cb = np.where(bad, 50.0, cb)
    if model_mm is not None:
        d = np.asarray(outline, float) * np.asarray(sp, float) - fr.centre
        th = np.arctan2(d[:, 0], d[:, 1]) % (2 * np.pi)
        models = _wrap_interp(fr.theta, th, np.asarray(model_mm, float)) > 0
    else:
        models = np.zeros(N_COLS, bool)
    beta = np.where(rough > ROUGH_MM, NO_BARK["rough"],
                    np.where(models, NO_BARK["smooth_models_bark"], NO_BARK["smooth"]))
    C = np.vstack([beta[None, :], cb]).T                       # N_COLS x (1 + rows)
    return fr, depth, C


def solve_slices(costs) -> list:
    """PolarBoundary per slice from [(frame, depth, C), ...], solved as one padded batch."""
    if not costs:
        return []
    K = max(c[2].shape[1] for c in costs)
    batch = np.full((len(costs), N_COLS, K), 50.0)
    for i, (_, _, C) in enumerate(costs):
        batch[i, :, :C.shape[1]] = C
    k = solve.solve_closed(batch, max_jump=2, jump_cost=JUMP)
    out = []
    for i, (fr, depth, C) in enumerate(costs):
        ki = np.clip(k[i], 0, C.shape[1] - 1)
        has = ki > 0
        rad = fr.rref - depth[np.maximum(ki - 1, 0)]
        out.append(PolarBoundary(fr, rad, has))
    return out


def outline_depths(pb: PolarBoundary, outline: np.ndarray, normals: np.ndarray, sp,
                   max_mm: float = 30.0, dt_mm: float = 0.25) -> np.ndarray:
    """Per outline point, the distance (mm) along its inward normal to the boundary; 0 where no bark."""
    fr = pb.frame
    p = np.asarray(outline, float) * np.asarray(sp, float)
    t = np.arange(0.0, max_mm + dt_mm / 2, dt_mm)
    q = p[:, None, :] + np.asarray(normals, float)[:, None, :] * t[None, :, None]
    d = q - fr.centre
    th = np.arctan2(d[..., 0], d[..., 1]) % (2 * np.pi)
    rho = np.hypot(d[..., 0], d[..., 1])
    idx = np.rint(th / (2 * np.pi) * N_COLS).astype(int) % N_COLS
    inside = (rho <= pb.radius[idx]) & pb.has_bark[idx]
    hit = inside.any(axis=1)
    depth = np.where(hit, t[np.argmax(inside, axis=1)], 0.0)
    pt = np.arctan2(p[:, 0] - fr.centre[0], p[:, 1] - fr.centre[1]) % (2 * np.pi)
    depth[~pb.has_bark[np.rint(pt / (2 * np.pi) * N_COLS).astype(int) % N_COLS]] = 0.0
    depth[depth < solve.MIN_DEPTH_MM] = 0.0
    return depth
