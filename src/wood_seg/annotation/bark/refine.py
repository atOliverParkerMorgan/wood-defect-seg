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

After the user's drawings of 2026-11-06/08 (review 2, round 4): on DUB_4 the user drew bark and wood along the edge of
20 consecutive frames ("they are not perfect but good approximation ... get the idea"), the fourth time they said its
only bark is the loose plates. The log is partly debarked: on the bare sides oak's rays run up to the surface through a
darker, dried band; where bark is left it is a bright plate without rays, 4-15 mm thick, often over an air gap or a
seam of galleries. The ruling of round 2 (bark at most 3.5 mm) left a band of bark on the bare sides and cut the thick
plates in half (frame 8: the plate's lower part was Healthy wood). A ruling `learn` now lets the drawings decide where a
log has bark, for every slice (`learn_presence`): per column, four features of the polar image (LEARN_FEATURES: the
outer 3 mm brighter than the wood 5-9 mm down; rays continuing from the surface layer to 4-6 mm, as a correlation
around the log; the depth of the darkest seam under the surface; the outer layer's fine texture), a logistic regression
fitted on the columns the user drew (bark at the surface, or wood up to it), used only when enough columns of both kinds
were drawn (LEARN_MIN_COLS) and it predicts held-out stretches of the log well (LEARN_MIN_ACC; DUB_4: 0.97 per frame).
Where it says bark, the bark goes down to the seam (`seam_line`: to the air where the seam is an air gap, else where the
grey drops halfway from the plate's grey to the seam's darkest, SEAM_FRAC; the user's drawn plates end 0.0 mm from it,
median, 0.5 mm deeper over air gaps: their drawings, not perfect, set the noise); where it says none, there is no
bark, also beyond the smoothed outline. The gap, bulge and depth-cap steps are skipped on such a log; the drawings
themselves (hints) still move the line where they are, last.

After the audit of round 6 (2026-11-18): on logs the user never drew on (DUB_9, DUB_20, DUB_8) the gap step had
painted a 2-3 mm band of bark over bare wood (rings and rays to the surface, both models no bark), the band the user
drew away on DUB_25/26. A presence model pooled over the drawn columns of six logs (configs/rulings/
presence_pooled.json, the four features of round 4) now gates the gap step (a gap column is filled only where it says
bark, GAP_PRES_P) and clears bark at most BARE_THIN_MM thick where it is sure there is none (BARE_P) over BARE_RUN_DEG,
on every log but the stripe logs (where it fails) and a learned log, and only where the nnU-Net models' consensus has
no bark within MODELS_MM of the surface either (the first full run: alone, the pooled model took thin smooth bark on
DUB_10 for bare wood). The user's own drawings still move the line last.
And a ruling `deeper_mm` per log (DUB_23/24/27/28/31/34) moves the line that far down where there is bark: the user's
bark areas there end 2.3-4.5 mm under it, steadily along each log (the inner bark).

After the author's note of 2026-12-01 ("Log 18 is missing half of the bark somewhere in the middle"): where a crack
through the pith splits a cross-section in two (DUB_18 z 1278-1521, 58 slices; DUB_13 11, DUB_36 3, DUB_8 1), the
approved layer, built from the largest piece of material only (`surface.slice_geometry`), left the other half OUTSIDE,
so its bark became Healthy wood, and ran the bark down the split's face of the half it kept (the band the bark_split
ruling of 2026-11-30 removes on DUB_18). Here the pieces `background.log_slice` joins to the log (at least PIECE_MM2,
within PIECE_GAP_MM: the same rule that makes them log material later) join the layer as wood before any step, so each
step sees the whole section (the split's face is deep inside it, not a surface); after the smoothing along the log, a
column of such a piece that has no line takes it from the nearest slices without a split, at most SPLIT_REACH_MM along
the log each way, interpolated between the two sides (bark changes slowly along the log; a crack opening does not
change it).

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
# learned presence (round 4, 2026-11-12): see the module doc
LEARN_FEATURES = ("bright", "rays", "seam", "texture")
LEARN_DEG = 3.0           # the bark probability is averaged over +- this around the log
LEARN_TOP_MM = 2.0        # a column's drawn class at the surface: the drawing covers half of the rows this deep
LEARN_MIN_COLS = 300      # drawn columns of each kind (bark at the surface, wood up to it) needed to learn
LEARN_MIN_ACC = 0.9       # held-out accuracy (one stretch of LEARN_GROUP slices left out at a time) needed to use it
LEARN_GROUP = 70          # slices per held-out stretch (two of the page's frames)
LEARN_EVERY = 3           # every n-th slice with drawings is read for learning
LEARN_L2 = 1.0
SEAM_MM = (2.0, 16.0)     # the seam under a bark plate: the darkest grey this deep under the surface
SEAM_FRAC = 0.5           # the plate ends where the grey has dropped this far from the plate's grey to the seam's
RULINGS = Path(__file__).resolve().parents[4] / "configs" / "rulings" / "bark.json"
# round 6 (audit): a presence model pooled over the drawn columns of six logs gates the gap step and clears thin bark
# on bare wood (module doc)
POOLED = Path(__file__).resolve().parents[4] / "configs" / "rulings" / "presence_pooled.json"
GAP_PRES_P = 0.5          # a gap column is filled only where the pooled model says bark at least this likely
BARE_P = 0.2              # and bark is cleared where it says bark less likely than this ...
BARE_THIN_MM = 6.0        # ... the layer's bark is at most this thick (DUB_25/26: the drawn-away band 4-5 mm, p90 6-7) ...
BARE_RUN_DEG = 10.0       # ... over at least this much of the circumference
MODELS_MM = 10.0          # and only where the nnU-Net models' consensus has no bark this deep under the surface
SPLIT_REACH_MM = 40.0     # a split cross-section's missing line comes from unsplit slices this far along the log
SPLIT_TOP_MM = 3.0        # a column belongs to a split-off piece when the piece lies this close under the outline
SPLIT_MIN_MM2 = 5000.0    # a split-off part of the section is at least this big (background.SPLIT_MM2) ...
SPLIT_CORE_MM = 10.0      # ... and this thick inside (a bark plate, at most 15 mm thick, is never more than 7.5 mm)
PARAMS = dict(N_THETA=N_THETA, DR=DR, SLAB=SLAB, DARK_BAND=sorted(DARK_BAND), BARK_REF_MM=BARK_REF_MM, DROP=DROP,
              STAY_MM=STAY_MM, BAND_SEARCH_MM=BAND_SEARCH_MM, GAP_DEG=GAP_DEG, SIDE_COLS=SIDE_COLS, FLAT_MM=FLAT_MM, FLAT_FRAC=FLAT_FRAC,
              BULGE_DEG=BULGE_DEG, BULGE_MM=BULGE_MM, SMOOTH_SLICES=SMOOTH_SLICES, MIN_BARK_MM=MIN_BARK_MM,
              DESPIKE_DEG=DESPIKE_DEG, STRIPE_HU=STRIPE_HU, STRIPE_PEAK_MM=STRIPE_PEAK_MM, STRIPE_WOOD_MM=STRIPE_WOOD_MM,
              STRIPE_FRAC=STRIPE_FRAC, STRIPE_UP_MM=STRIPE_UP_MM, STRIPE_SMOOTH=STRIPE_SMOOTH, HINT_SMOOTH=HINT_SMOOTH,
              HINT_MARGIN_MM=HINT_MARGIN_MM, LEARN_DEG=LEARN_DEG, LEARN_TOP_MM=LEARN_TOP_MM, LEARN_MIN_COLS=LEARN_MIN_COLS,
              LEARN_MIN_ACC=LEARN_MIN_ACC, LEARN_GROUP=LEARN_GROUP, LEARN_EVERY=LEARN_EVERY, SEAM_MM=SEAM_MM,
              SEAM_FRAC=SEAM_FRAC, GAP_PRES_P=GAP_PRES_P, BARE_P=BARE_P, BARE_THIN_MM=BARE_THIN_MM,
              BARE_RUN_DEG=BARE_RUN_DEG, MODELS_MM=MODELS_MM, SPLIT_REACH_MM=SPLIT_REACH_MM,
              SPLIT_TOP_MM=SPLIT_TOP_MM, SPLIT_MIN_MM2=SPLIT_MIN_MM2, SPLIT_CORE_MM=SPLIT_CORE_MM)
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


def read_learn(case: str, path: Path = RULINGS) -> bool:
    """Whether the ruling says *case*'s bark presence is learned from the user's drawings (module doc, round 4)."""
    p = Path(path)
    if not p.exists():
        return False
    return bool((json.loads(p.read_text()).get("logs", {}).get(case) or {}).get("learn"))


def load_pooled(path: Path = POOLED) -> Optional[dict]:
    """The pooled presence model (configs/rulings/presence_pooled.json: mu, sd, beta with the intercept last), or None."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def read_deeper(case: str, path: Path = RULINGS) -> float:
    """The ruling's deeper_mm for *case* (round 6: the line moves this far down where there is bark), or 0."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return float((json.loads(p.read_text()).get("logs", {}).get(case) or {}).get("deeper_mm", 0.0))


def _rows_below(P: np.ndarray, surf: np.ndarray, a_mm: float, b_mm: float) -> np.ndarray:
    """The rows a_mm..b_mm under each column's surface row (clipped to the image)."""
    idx = np.maximum(surf, 0)[None, :] + np.arange(int(round(a_mm / DR)), int(round(b_mm / DR)))[:, None]
    return np.take_along_axis(P, np.clip(idx, 0, P.shape[0] - 1), axis=0)


def presence_features(P: np.ndarray, surf: np.ndarray) -> np.ndarray:
    """Per column (angles x LEARN_FEATURES) of a polar image: whether bark is left there (module doc, round 4)."""
    w = 2 * int(round(LEARN_DEG * N_THETA / 360.0)) + 1
    smooth = lambda v: ndi.uniform_filter1d(v, w, mode="wrap")
    H = P - ndi.uniform_filter1d(P, 2 * int(round(1.5 * N_THETA / 360.0)) + 1, axis=1, mode="wrap")   # rays, rings out
    a, b = _rows_below(H, surf, 0.75, 2.5).mean(axis=0), _rows_below(H, surf, 4.0, 6.0).mean(axis=0)
    ma, mb = smooth(a), smooth(b)
    cov = smooth(a * b) - ma * mb
    var = (smooth(a * a) - ma * ma) * (smooth(b * b) - mb * mb)
    rays = cov / np.sqrt(np.maximum(var, 0) + 1e-6)
    outer, wood = _rows_below(P, surf, 0.75, 3.0).mean(axis=0), _rows_below(P, surf, 5.0, 9.0).mean(axis=0)
    seam = wood - _rows_below(P, surf, *SEAM_MM).min(axis=0)
    return np.stack([smooth(outer - wood), rays, smooth(seam), smooth(np.abs(a))], axis=1)


def seam_line(P: np.ndarray, surf: np.ndarray, dep: np.ndarray, air_thr: Optional[float] = None) -> np.ndarray:
    """Per column, the bottom of a bark plate (mm below the smoothed outline, like the line; NaN off the log): above
    the darkest seam SEAM_MM under the surface, where the grey has dropped SEAM_FRAC of the way from the plate's grey
    (1-3 mm under the surface) to the seam's; where the seam is an air gap (below *air_thr*), down to the air, so no
    line of wood is left between the plate and the gap."""
    sm = ndi.uniform_filter1d(P, 2 * int(round(1.0 * N_THETA / 360.0)) + 1, axis=1, mode="wrap")
    out = np.full(P.shape[1], np.nan)
    s0, s1 = (int(round(m / DR)) for m in SEAM_MM)
    r1, r3 = int(round(1.0 / DR)), int(round(3.0 / DR))
    for j in np.flatnonzero(surf >= 0):
        s = int(surf[j])
        a, b = s + s0, min(s + s1, P.shape[0])
        if b - a < 4:
            continue
        k = a + int(np.argmin(sm[a:b, j]))
        if air_thr is not None and sm[k, j] < air_thr:
            r = k
            while r > s + r1 and sm[r - 1, j] < air_thr:
                r -= 1
            out[j] = dep[r]
            continue
        thr = sm[k, j] + SEAM_FRAC * (float(np.median(sm[s + r1:s + r3, j])) - sm[k, j])
        r = k
        while r > s + r1 and sm[r - 1, j] < thr:
            r -= 1
        out[j] = dep[r]
    return out


def drawn_columns(hint_polar, surf: np.ndarray) -> np.ndarray:
    """Per column what the user drew at the surface: 2 bark, 1 wood up to it, 0 neither or both."""
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD

    n = int(round(LEARN_TOP_MM / DR))
    got = {P_BARK: np.zeros(len(surf), bool), P_WOOD: np.zeros(len(surf), bool)}
    for T, fill, A in hint_polar:
        if T in got:
            got[T] |= _rows_below(A.astype(np.uint8), surf, 0.0, LEARN_TOP_MM).sum(axis=0) >= n // 2
    out = np.zeros(len(surf), np.uint8)
    out[got[P_WOOD] & ~got[P_BARK]] = 1
    out[got[P_BARK] & ~got[P_WOOD]] = 2
    out[surf < 0] = 0
    return out


def _logit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic regression (classes weighted equally, L2), by Newton steps: the weights, intercept last."""
    Xb = np.c_[X, np.ones(len(X))]
    w = np.where(y, 0.5 / max(y.sum(), 1), 0.5 / max((~y).sum(), 1)) * len(y)
    beta = np.zeros(Xb.shape[1])
    reg = LEARN_L2 * np.eye(len(beta))
    reg[-1, -1] = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ beta, -30, 30)))
        g = Xb.T @ (w * (y - p)) - reg @ beta
        H = Xb.T @ (Xb * (w * p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.abs(step).max() < 1e-6:
            break
    return beta


def fit_presence(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """The model of `learn_presence` from drawn columns (features, bark?, stretch of the log), with its held-out
    accuracy: each stretch predicted by a model fitted on the others."""
    model = {"n_bark": int(y.sum()), "n_wood": int((~y).sum()), "acc": None, "used": False}
    if min(model["n_bark"], model["n_wood"]) < LEARN_MIN_COLS:
        return model
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    hits, per = 0, {}
    for gi in np.unique(groups):
        test = groups == gi
        if test.all() or y[~test].all() or not y[~test].any():
            continue
        beta = _logit(Z[~test], y[~test])
        ok = ((np.c_[Z[test], np.ones(test.sum())] @ beta) > 0) == y[test]
        hits += int(ok.sum())
        per[int(gi)] = round(float(ok.mean()), 3)
    held = sum(int((groups == g).sum()) for g in per)
    model.update(mu=mu.tolist(), sd=sd.tolist(), beta=_logit(Z, y).tolist(), held_out=per,
                 acc=round(hits / held, 4) if held else None)
    model["used"] = bool(model["acc"] is not None and model["acc"] >= LEARN_MIN_ACC)
    return model


def predict_presence(model: dict, X: np.ndarray) -> np.ndarray:
    """The bark probability per column, averaged over +-LEARN_DEG around the log."""
    Z = (X - np.asarray(model["mu"])) / np.asarray(model["sd"])
    p = 1.0 / (1.0 + np.exp(-np.clip(np.c_[Z, np.ones(len(Z))] @ np.asarray(model["beta"]), -30, 30)))
    return ndi.uniform_filter1d(p, 2 * int(round(LEARN_DEG * N_THETA / 360.0)) + 1, mode="wrap")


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


def _polar_slice(slab: np.ndarray, layer2d: np.ndarray, sp, air_thr: float):
    """(centre, angles, outline radii, depth per row, polar image, polar layer, surface row per column) of one
    cross-section, or None off the log."""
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
    return c, th, rs, dep, P, lay, surf


def refine_slice(slab: np.ndarray, layer2d: np.ndarray, sp, air_thr: float, dark_band: bool,
                 max_bark_mm: Optional[float], stripe: bool = False, hints: Sequence = (),
                 learned: Optional[dict] = None, deeper_mm: float = 0.0, pooled: Optional[dict] = None,
                 models_bark: Optional[np.ndarray] = None) -> Optional[dict]:
    """Polar frame and per angle the refined line (mm below the smoothed outline; NaN: no bark) of one cross-section.
    *hints*: the user's drawn bark and wood on this slice, (class, fill, 2-D mask). *learned*: a model of
    `learn_presence` that decides where the bark is (module doc, round 4). *deeper_mm*: a ruling moves the line this
    far down where there is bark, before the drawings (module doc, round 6). *pooled*: the pooled presence model
    (`load_pooled`): gap columns are filled only where it says bark (GAP_PRES_P), and thin bark goes where it is sure
    there is none (BARE_P, BARE_THIN_MM, over BARE_RUN_DEG); *models_bark* (the models' consensus Bark on this slice):
    neither where the models see bark within MODELS_MM of the surface (the first full run: thin smooth bark on DUB_10
    the pooled model alone took for bare wood)."""
    got = _polar_slice(slab, layer2d, sp, air_thr)
    if got is None:
        return None
    c, th, rs, dep, P, lay, surf = got
    wood = lay == WOOD
    first_wood = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
    has = (lay == BARK).any(axis=0) & (first_wood > 0)
    line = np.where(has, dep[np.maximum(first_wood, 0)], np.nan)
    surf_mm = np.where(surf >= 0, dep[np.maximum(surf, 0)], np.nan)
    stats = {"band": 0, "gap": 0, "flat": 0, "bulge": 0, "ruling": 0, "despike": 0, "stripe": 0, "hint": 0,
             "learned_bark": 0, "learned_bare": 0, "deeper": 0, "gap_bare": 0, "bare": 0}
    cleared = np.zeros(N_THETA, bool)
    if learned is not None:
        on = (predict_presence(learned, presence_features(P, surf)) > 0.5) & (surf >= 0)
        seam = seam_line(P, surf, dep, air_thr)
        has = on & np.isfinite(seam)
        line = np.where(has, seam, np.nan)
        cleared = (surf >= 0) & ~has          # no bark plate here: nor loose bark beyond the smoothed outline
        stats["learned_bark"], stats["learned_bare"] = int(has.sum()), int(cleared.sum())
        dark_band, max_bark_mm, stripe, deeper_mm = False, None, False, 0.0
    if dark_band:
        b = band_depth(P, surf)
        ok = b > 0
        stats["band"] = int(ok.sum())
        line = np.where(ok, dep[np.maximum(b, 0)], line)
        has = has | ok
    pres = predict_presence(pooled, presence_features(P, surf)) if pooled is not None and learned is None else None
    if pres is not None and models_bark is not None:
        _, mb = unwrap(models_bark.astype(np.uint8), c, th, rs, sp, order=0)
        seen = _rows_below((mb > 0).astype(np.uint8), surf, 0.0, MODELS_MM).any(axis=0) & (surf >= 0)
        pres = np.where(seen, np.maximum(pres, 1.0), pres)          # the models see bark: not bare
    if pres is not None:
        # thin bark where the pooled model is sure there is none, over a stretch (DUB_9/20, like DUB_25/26 drawn)
        thin = has & np.isfinite(line - surf_mm) & ((line - surf_mm) <= BARE_THIN_MM) & (pres < BARE_P)
        go = np.zeros(N_THETA, bool)
        for run in _runs(thin) if thin.any() else []:
            if len(run) >= BARE_RUN_DEG / 360.0 * N_THETA:
                go[run] = True
        stats["bare"] = int(go.sum())
        has = has & ~go
        cleared = cleared | go
    flat = straight(rs, th) & np.isfinite(surf_mm) & (learned is None)
    stats["flat"] = int((flat & has).sum())
    has = has & ~flat
    line = np.where(has, line, np.nan)
    thick = line - surf_mm
    gap_cols = int(round(GAP_DEG / 360.0 * N_THETA))
    if has.any() and not has.all() and learned is None:     # a learned log's bare stretches are bare, not gaps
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
            if pres is not None:                    # round 6: not over bare wood (DUB_9/20 audit)
                stats["gap_bare"] += int((ok & (pres[run] < GAP_PRES_P)).sum())
                ok &= pres[run] >= GAP_PRES_P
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
    # the cambium is smooth: no bulge deeper than its neighbours (a learned log's plates are 4-15 mm thick: no)
    if has.sum() > 10 and learned is None:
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
    if deeper_mm:
        line = np.where(has, line + deeper_mm, line)
        stats["deeper"] = int(has.sum())
    if len(hints):
        polar = []
        for T, fill, m in hints:
            _, A = unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)
            polar.append((T, fill, A > 0))
        stats["hint"] = apply_hints(line, has, surf_mm, dep, polar, cleared)
    line = np.where(has, np.maximum(line, surf_mm + MIN_BARK_MM), np.nan)
    return {"c": c, "th": th, "rs": rs, "line": line, "stats": stats, "cleared": cleared}


def _slab(ct: np.ndarray, axis: int, z: int) -> np.ndarray:
    n = ct.shape[axis]
    return np.mean([np.asarray(slice_of(ct, axis, k), np.float32)
                    for k in range(max(z - SLAB, 0), min(z + SLAB + 1, n))], axis=0)


def _hint_masks(hints: Dict[int, list], z: int, shape) -> list:
    out = []
    for T, fill, xs, ys in hints.get(z, ()):
        m = np.zeros(shape, bool)
        ok = (xs >= 0) & (ys >= 0) & (xs < m.shape[0]) & (ys < m.shape[1])
        m[xs[ok], ys[ok]] = True
        out.append((T, fill, m))
    return out


def learn_presence(ct: np.ndarray, layer: np.ndarray, axis: int, sp, air_thr: float,
                   hints: Dict[int, list]) -> dict:
    """Where the log has bark, learned from the user's drawn bark and wood (module doc, round 4): the model of
    `fit_presence` from every LEARN_EVERY-th slice with drawings."""
    X, y, g = [], [], []
    for z in sorted(hints)[::LEARN_EVERY]:
        L = np.asarray(slice_of(layer, axis, z))
        got = _polar_slice(_slab(ct, axis, z), L, sp, air_thr)
        if got is None:
            continue
        c, th, rs, dep, P, lay, surf = got
        polar = [(T, fill, unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)[1] > 0)
                 for T, fill, m in _hint_masks(hints, z, L.shape)]
        cols = drawn_columns(polar, surf)
        ok = cols > 0
        if ok.any():
            X.append(presence_features(P, surf)[ok])
            y.append(cols[ok] == 2)
            g.append(np.full(int(ok.sum()), z // LEARN_GROUP))
    if not X:
        return {"n_bark": 0, "n_wood": 0, "acc": None, "used": False}
    return fit_presence(np.concatenate(X), np.concatenate(y), np.concatenate(g))


def split_pieces(ct: np.ndarray, layer: np.ndarray, axis: int, sp, air_thr: float) -> Dict[int, np.ndarray]:
    """{slice: 2-D mask} of the material the layer leaves OUTSIDE in pieces that `background.log_slice` joins to the
    log and that are a part of the section split off by a wide crack (module doc, 2026-12-01): at least SPLIT_MIN_MM2
    and SPLIT_CORE_MM thick inside. Loose bark plates and slabs (thin), small bits and the scanner support (20-35 mm
    off the log) are not joined."""
    from wood_seg.annotation.background import log_slice
    from wood_seg.annotation.bark.surface import STRUCT8

    px = float(np.prod(sp))
    out: Dict[int, np.ndarray] = {}
    for z in range(layer.shape[axis]):
        L = np.asarray(slice_of(layer, axis, z))
        if (L == UNTOUCHED).all() or not (L != OUTSIDE).any():
            continue
        mat = np.asarray(slice_of(ct, axis, z)) > air_thr
        lab, k = ndi.label(mat & (L == OUTSIDE), structure=STRUCT8)
        if not k:
            continue
        sizes = np.bincount(lab.ravel()) * px
        sizes[0] = 0
        big = np.flatnonzero(sizes >= SPLIT_MIN_MM2)
        if not big.size:
            continue
        got = log_slice(mat, np.asarray(sp, float))
        if got is None:
            continue
        inside = np.bincount(lab[got[0]], minlength=k + 1)
        core = ndi.maximum(ndi.distance_transform_edt(lab > 0, sampling=sp), lab, big)
        keep = [int(i) for i, c in zip(big, np.atleast_1d(core))
                if inside[i] >= 0.9 * np.count_nonzero(lab == i) and c >= SPLIT_CORE_MM]
        if keep:
            out[z] = np.isin(lab, keep)
    return out


def _piece_columns(piece: np.ndarray, r: dict, sp) -> np.ndarray:
    """Per column of a slice's polar frame: whether a split-off piece lies within SPLIT_TOP_MM under the outline."""
    dep, A = unwrap(piece.astype(np.uint8), r["c"], r["th"], r["rs"], sp, order=0)
    top = (dep >= -UP_MM) & (dep <= SPLIT_TOP_MM)
    return (A[top] > 0.5).any(axis=0)


def fill_split(Lm: np.ndarray, keys: Sequence[int], cols: Dict[int, np.ndarray], reach: int) -> int:
    """Fill, in place, the lines (slices x angles, NaN = no bark) of the split slices' piece columns *cols* that have
    none, from the nearest unsplit slices at most *reach* slices away along the log, interpolated between the two
    sides (one side where only one has a line). Returns the number of columns filled."""
    zs = np.asarray(keys)
    unsplit = np.array([z not in cols for z in keys])
    n = 0
    for i, z in enumerate(keys):
        if z not in cols:
            continue
        need = cols[z] & ~np.isfinite(Lm[i])
        if not need.any():
            continue
        side = []
        for sel in (np.flatnonzero(unsplit & (zs < z) & (zs >= z - reach))[::-1],
                    np.flatnonzero(unsplit & (zs > z) & (zs <= z + reach))):
            if not sel.size:
                side.append((np.full(Lm.shape[1], np.nan), np.full(Lm.shape[1], np.inf)))
                continue
            B = Lm[sel]                                       # nearest slice first
            ok = np.isfinite(B)
            first = np.argmax(ok, axis=0)
            got = ok.any(axis=0)
            val = np.where(got, B[first, np.arange(B.shape[1])], np.nan)
            dist = np.where(got, np.abs(zs[sel][first] - z), np.inf)
            side.append((val, dist))
        (va, da), (vb, db) = side
        both = np.isfinite(va) & np.isfinite(vb)
        val = np.where(both, (va * db + vb * da) / np.where(both, da + db, 1), np.where(np.isfinite(va), va, vb))
        put = need & np.isfinite(val)
        Lm[i, put] = val[put]
        n += int(put.sum())
    return n


def refine_layer(ct: np.ndarray, layer: np.ndarray, axis: int, zooms: Sequence[float], air_thr: float,
                 case: str = "", max_bark_mm: Optional[float] = None, stripe: bool = False,
                 hints: Optional[Dict[int, list]] = None, learn: bool = False, deeper_mm: float = 0.0,
                 pooled: Optional[dict] = None, models_bark: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, Dict[str, object]]:
    """The layer with the refined bark (module doc) and what each step did. *hints*: {slice: [(class, fill, xs, ys)]},
    the user's drawn bark and wood (`annotation.pins.layer_hints`). *learn*: decide where the bark is from them
    (`learn_presence`), where they teach it well enough. *deeper_mm*: the ruling of round 6 (`read_deeper`).
    *pooled*: the pooled presence model of round 6 (`load_pooled`; not on the stripe logs, where it fails);
    *models_bark*: the models' consensus Bark (a boolean volume), which vetoes it."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = ct.shape[axis]
    hints = hints or {}
    # a section split by a wide crack is one log (module doc, 2026-12-01): its other half joins the layer as wood
    pieces = split_pieces(ct, layer, axis, sp, air_thr)
    if pieces:
        layer = np.array(layer, np.uint8, copy=True)
        for z, m in pieces.items():
            slice_of(layer, axis, z)[m] = WOOD
    model = learn_presence(ct, layer, axis, sp, air_thr, hints) if learn else None
    learned = model if model and model["used"] else None
    per: Dict[int, dict] = {}
    for z in range(n):
        L = np.asarray(slice_of(layer, axis, z))
        if (L == UNTOUCHED).all() or not (L != OUTSIDE).any():
            continue
        r = refine_slice(_slab(ct, axis, z), L, sp, air_thr, case in DARK_BAND, max_bark_mm, stripe=stripe,
                         hints=_hint_masks(hints, z, L.shape), learned=learned, deeper_mm=deeper_mm, pooled=pooled,
                         models_bark=None if models_bark is None else np.asarray(slice_of(models_bark, axis, z)))
        if r is not None:
            if z in pieces:
                r["piece_cols"] = _piece_columns(pieces[z], r, sp)
            per[z] = r
    out = np.array(layer, np.uint8, copy=True)
    stats: Dict[str, object] = {"slices": len(per), "to_bark": 0, "to_wood": 0,
                                "steps": {k: int(sum(per[z]["stats"][k] for z in per))
                                          for k in ("band", "gap", "flat", "bulge", "ruling", "despike", "stripe",
                                                    "hint", "learned_bark", "learned_bare", "deeper", "gap_bare",
                                                    "bare")}}
    vox2 = float(np.prod(sp))
    stats["split"] = {"slices": len(pieces), "piece_mm2": round(sum(float(m.sum()) for m in pieces.values()) * vox2, 1),
                      "z": [min(pieces), max(pieces)] if pieces else None, "filled_cols": 0}
    if model is not None:
        stats["learn"] = {k: v for k, v in model.items() if k not in ("mu", "sd")}
        stats["learn"]["features"] = list(LEARN_FEATURES)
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
    piece_cols = {z: per[z]["piece_cols"] for z in keys if "piece_cols" in per[z]}
    if piece_cols:
        reach = int(round(SPLIT_REACH_MM / float(zooms[axis])))
        stats["split"]["filled_cols"] = fill_split(Lm, keys, piece_cols, reach)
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
        if z in pieces:
            # the joined pieces were OUTSIDE in the approved layer: their bark is not a move of the line
            on_piece = pieces[z][rows, cols]
            stats["split"]["piece_bark_vox"] = stats["split"].get("piece_bark_vox", 0) + int((bark & on_piece).sum())
            bark_cnt = bark & ~on_piece
        else:
            bark_cnt = bark
        stats["to_bark"] += int((bark_cnt & (was == WOOD)).sum())
        stats["to_wood"] += int((~bark & (was == BARK)).sum())
        L[rows, cols] = np.where(bark, BARK, WOOD)
    return out, stats
