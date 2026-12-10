"""A sawing simulation: which rotation of the log gives the most valuable boards (docs/specs/SAWMILL_LAYERS.md).

What industrial log CT is used for in sawmills is mainly this decision: before the first cut, turn the log so that the
knots, rot and cracks fall into as few boards as possible (rotation optimisation). Here, in a coarse grid:

  - the log is sawn straight through-and-through (live sawing): boards THICK_MM thick with KERF_MM between them,
    parallel to a plane through the log's straight axis (the line through the first and last slice's centre) at a
    rotation theta, and shifted by an offset;
  - each board is edged to the width where it is full thickness over EDGE_LEN_SHARE of its length (no wane);
  - its face map (z along the log x width) marks a cell as defect where any voxel through the board's thickness is a
    defect; defects spoil SPOIL_MM round them (a cutting cannot run right up to a knot);
  - the board's grade follows its number of defects (pin knots and bud traces do not count, nor specks under
    MIN_DEFECT_CELLS; they still spoil the clear share) and its clear share (GRADE_RULES), capped by hard defects (rot,
    a dead knot, the pith, insect holes: HARD);
  - value = sum of edged board volume x the grade's price factor (PRICE). Prices and limits are placeholders, written
    down so that a mill's own numbers can replace them; the result to read is the spread between rotations.

Classes of the coarse volume (`classes`): 0 outside, 1 wood, 2 sound knot, 3 dead knot, 4 rot, 5 crack, 6 insect,
7 pith, 8 pin knot / bud trace.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

OUT, WOOD, KNOT_SOUND, KNOT_DEAD, ROT, CRACK, INSECT, PITH, PIN = range(9)
DEFECT = (KNOT_SOUND, KNOT_DEAD, ROT, CRACK, INSECT, PITH, PIN)
HARD = {ROT: "C", KNOT_DEAD: "B", PITH: "B", INSECT: "B"}          # a board with one of these grades no better
# grades as in hardwood rules: a clear board is worth most; a better grade allows few defects and needs most of the
# face clear (the share of the edged face outside the spoiled zones round defects)
GRADE_RULES = (("A", 0, 1.0), ("B", 2, 0.75), ("C", 10 ** 9, 0.4), ("D", 10 ** 9, 0.0))   # (grade, defects, clear)
PRICE = {"A": 1.0, "B": 0.6, "C": 0.35, "D": 0.15}
THICK_MM = 27.0
KERF_MM = 4.0
MIN_WIDTH_MM = 60.0
EDGE_LEN_SHARE = 0.9
SPOIL_MM = 10.0
MIN_DEFECT_CELLS = 4     # a defect that counts against a grade covers at least this many cells of the face (~10 mm2)
ORDER = "ABCD"


def _worse(a: str, b: str) -> str:
    return a if ORDER.index(a) > ORDER.index(b) else b


def rotate_slices(C: np.ndarray, centre: np.ndarray, theta_deg: float) -> np.ndarray:
    """C (z, y, x) with each slice rotated by theta about centre[z] (y, x), nearest neighbour, into a square frame
    centred on that point, so the board direction becomes the rows."""
    nz, ny, nx = C.shape
    half = int(np.ceil(np.hypot(ny, nx) / 2))
    t = np.radians(theta_deg)
    rr, cc = np.mgrid[-half:half, -half:half].astype(np.float32)
    ys = rr * np.cos(t) - cc * np.sin(t)
    xs = rr * np.sin(t) + cc * np.cos(t)
    out = np.zeros((nz, 2 * half, 2 * half), C.dtype)
    for z in range(nz):
        out[z] = ndi.map_coordinates(C[z], [ys + centre[z, 0], xs + centre[z, 1]], order=0, cval=OUT)
    return out


def boards(R: np.ndarray, cell_mm: Tuple[float, float], offset_mm: float = 0.0,
           thick_mm: float = THICK_MM, kerf_mm: float = KERF_MM) -> List[Dict]:
    """The boards of a rotated volume R (z, u, w): u = across the boards (cell_mm[1] per row), w = their width. Each
    board: rows, the edged width columns, its face map of the worst defect class per (z, w) cell, and its grade."""
    nz, nu, nw = R.shape
    cu = cell_mm[1]
    t, k = thick_mm / cu, kerf_mm / cu
    u0 = (nu / 2 + offset_mm / cu) % (t + k) - (t + k)
    out = []
    while u0 < nu:
        a, b = int(round(u0)), int(round(u0 + t))
        u0 += t + k
        if b <= 0 or a >= nu:
            continue
        a, b = max(a, 0), min(b, nu)
        sl = R[:, a:b, :]
        full = (sl != OUT).all(axis=1)                               # (z, w): full thickness here
        cols = full.mean(axis=0) >= EDGE_LEN_SHARE
        if cols.sum() * cell_mm[1] < MIN_WIDTH_MM:
            continue
        # the edged board: the longest run of good columns
        lab, n = ndi.label(cols)
        if n == 0:
            continue
        best = int(np.argmax(np.bincount(lab)[1:])) + 1
        w = lab == best
        sub = sl[:, :, w]
        defect = np.zeros(sub.shape[::2], np.uint8)                  # (z, width)
        for c in DEFECT:
            m = (sub == c).any(axis=1)
            defect[m & (defect == 0)] = c
        out.append({"rows": (a, b), "width_mm": float(w.sum() * cell_mm[1]), "face": defect,
                    "volume_cm3": float(nz * (b - a) * w.sum()) * cell_mm[0] * cell_mm[1] ** 2 / 1000})
    return out


def grade(board: Dict, cell_mm: Tuple[float, float], spoil_mm: float = SPOIL_MM) -> Dict:
    face = board["face"]
    bad = face > 0
    if bad.any():
        k = (max(1, int(round(spoil_mm / cell_mm[0]))), max(1, int(round(spoil_mm / cell_mm[1]))))
        bad = ndi.binary_dilation(bad, np.ones((2 * k[0] + 1, 2 * k[1] + 1), bool))
    clear = 1.0 - float(bad.mean())
    n_def = 0
    hard = (face > 0) & (face != PIN)                       # pin knots and bud traces are allowed (character grades)
    if hard.any():
        lab, n = ndi.label(hard)
        n_def = int((np.bincount(lab.ravel())[1:] >= MIN_DEFECT_CELLS).sum())
    g = next(name for name, nmax, lim in GRADE_RULES if n_def <= nmax and clear >= lim)
    for c, cap in HARD.items():
        if (face == c).any():
            g = _worse(g, cap)
    return {"grade": g, "clear_share": round(clear, 3), "n_defects": n_def,
            "defects": {int(c): int((face == c).sum()) for c in DEFECT if (face == c).any()}}


def simulate(C: np.ndarray, centre: np.ndarray, cell_mm: Tuple[float, float], thetas: Sequence[float],
             offsets: Sequence[float] = (0.0, (THICK_MM + KERF_MM) / 2)) -> List[Dict]:
    """Value per (rotation, offset): boards, grades, value."""
    res = []
    for th in thetas:
        R = rotate_slices(C, centre, th)
        for off in offsets:
            bs = boards(R, cell_mm, off)
            gs = [grade(b, cell_mm) for b in bs]
            value = sum(b["volume_cm3"] * PRICE[g["grade"]] for b, g in zip(bs, gs))
            res.append({"theta": float(th), "offset_mm": float(off), "value": round(value, 1),
                        "volume_cm3": round(sum(b["volume_cm3"] for b in bs), 1),
                        "grades": {k: sum(g["grade"] == k for g in gs) for k in ORDER},
                        "boards": [{"rows": b["rows"], "width_mm": round(b["width_mm"], 1),
                                    "volume_cm3": round(b["volume_cm3"], 1), **g} for b, g in zip(bs, gs)]})
    return res
