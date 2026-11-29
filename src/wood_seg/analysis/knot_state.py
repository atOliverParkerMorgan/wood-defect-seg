"""Sound or dead, per knot (docs/specs/VALUE_7_12.md, item 8): features from the CT and a proposal.

Physics, checked on 20 knots of 15 mm and more (2026-11-29, `~/wood-review/rq/dead1`): at 0.8 mm a dead (overgrown,
decayed or loose) oak knot shows above all as **air inside the knot**: a black void in its core or at its outer end,
where the dead branch stub rotted or shrank (12 of the 20). Sound knots are bright and continuous with the wood, the
rings bending smoothly round them. A dark bark ring round the knot is rarely resolved. A 1-2 mm dark thread on the
knot's axis is the branch's own pith, not decay, so voids count by size.

Per knot: the knot mask, closed and with its holes filled in each cross-section, is the knot's body; `void` = body
voxels below VOID_HU that are not knot voxels and lie inside the log's solid section (never outside air or bark); `dark` = knot voxels darker than the wood round the knot by DARK_HU. Along the knot, radial bins of
BIN_MM: the first bin (from the pith) whose void + dark share reaches DEAD_BIN_SHARE is where the knot turns dead
(`dead_from_r_mm`). Proposal: dead if the void is at least VOID_MIN_MM3 (or rot covers ROT_DEAD of the rim, or dark
covers DARK_DEAD of the knot); partly dead if that starts more than PARTLY_FRAC of the knot's radial length out; sound
if void, dark and rot all stay small; dead or partly dead otherwise (a blind check of 40 knots, 2026-11-29: 39 of
40 agree on sound against not sound).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import ndimage as ndi

VOID_HU = -400.0
DARK_HU = 120.0
BIN_MM = 5.0
DEAD_BIN_SHARE = 0.04
VOID_MIN_MM3 = 12.0
ROT_DEAD = 0.25
DARK_DEAD = 0.25
PARTLY_FRAC = 0.3
SOUND_VOID_MM3 = 4.0
SOUND_DARK = 0.08
SOUND_ROT = 0.05
WOOD_SHELL_MM = (2.0, 5.0)


INSIDE = (1, 2, 3, 5, 6)
CLOSE_VOX = 2


def _body(mask: np.ndarray, labels: np.ndarray, axis: int) -> tuple:
    """Per cross-section (normal to the log axis): the knot with its holes filled after a closing of CLOSE_VOX (a void
    that opens into a crack along the log is still enclosed in its own section), and the log's solid section (what
    lies under the bark, holes filled: outside air and bark furrows never count as voids)."""
    body = np.zeros(mask.shape, bool)
    solid = np.zeros(mask.shape, bool)
    st = ndi.generate_binary_structure(2, 1)
    for z in range(mask.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        m = mask[tuple(idx)]
        if m.any():
            c = ndi.binary_closing(np.pad(m, CLOSE_VOX), st, iterations=CLOSE_VOX)[CLOSE_VOX:-CLOSE_VOX, CLOSE_VOX:-CLOSE_VOX]
            body[tuple(idx)] = ndi.binary_fill_holes(c | m)
        solid[tuple(idx)] = ndi.binary_fill_holes(np.isin(labels[tuple(idx)], INSIDE))
    return body, solid


def features(mask: np.ndarray, ct: np.ndarray, labels: np.ndarray, r_mm: np.ndarray, zooms: Sequence[float],
             wood_label: int = 1, axis: int = 2) -> Dict[str, float]:
    """mask, ct, labels, r_mm: one box round one knot (r_mm = distance from the pith line per voxel); axis: the log
    axis of the box."""
    vox = float(np.prod(zooms))
    body, solid = _body(mask, labels, axis)
    ctf = np.asarray(ct, np.float32)
    void = body & ~mask & solid & (labels != 4) & (ctf < VOID_HU)
    # the wood round the knot: a shell WOOD_SHELL_MM out, wood label only
    d = ndi.distance_transform_edt(~body, sampling=zooms)
    shell = (d > WOOD_SHELL_MM[0]) & (d <= WOOD_SHELL_MM[1]) & (labels == wood_label)
    wood_med = float(np.median(ctf[shell])) if shell.sum() >= 20 else float("nan")
    knot_med = float(np.median(ctf[mask])) if mask.any() else float("nan")
    dark = mask & (ctf < wood_med - DARK_HU) if np.isfinite(wood_med) else np.zeros_like(mask)
    rb = r_mm[body]
    out = {"void_mm3": round(float(void.sum() * vox), 1), "void_share": round(float(void.sum() / max(body.sum(), 1)), 4),
           "dark_share": round(float(dark.sum() / max(mask.sum(), 1)), 4),
           "knot_minus_wood_hu": round(knot_med - wood_med, 1) if np.isfinite(wood_med) else None,
           "dead_from_r_mm": None}
    if rb.size:
        lo = np.floor(rb.min() / BIN_MM) * BIN_MM
        bins = np.floor((r_mm - lo) / BIN_MM).astype(int)
        bad = void | dark
        for b in range(int(np.nanmax(bins[body])) + 1):
            sel = body & (bins == b)
            if sel.sum() < 10:
                continue
            if bad[sel].mean() >= DEAD_BIN_SHARE:
                out["dead_from_r_mm"] = round(float(lo + b * BIN_MM), 1)
                break
    return out


def propose(f: Dict[str, float], row: Dict[str, float]) -> str:
    """sound / dead / partly / unsure from the features and the knot's row (`knots.measure`: rot_share, r_in, r_out)."""
    rot = float(row.get("rot_share", 0) or 0)
    dead = f["void_mm3"] >= VOID_MIN_MM3 or rot >= ROT_DEAD or f["dark_share"] >= DARK_DEAD
    if dead:
        r_in, r_out = float(row["r_in_mm"]), float(row["r_out_mm"])
        start = f.get("dead_from_r_mm")
        if start is not None and start > r_in + PARTLY_FRAC * (r_out - r_in):
            return "partly"
        return "dead"
    if f["void_mm3"] <= SOUND_VOID_MM3 and f["dark_share"] <= SOUND_DARK and rot <= SOUND_ROT:
        return "sound"
    # between the two tests: small voids or some rot on the rim. A blind check of 40 knots (2026-11-29) read all 10
    # such knots as dead or partly dead, so they are not "unsure" but dead, from where the damage starts
    r_in, r_out = float(row["r_in_mm"]), float(row["r_out_mm"])
    start = f.get("dead_from_r_mm")
    if start is not None and start > r_in + PARTLY_FRAC * (r_out - r_in):
        return "partly"
    return "dead"
