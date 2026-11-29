"""The inner bark (living phloem) under the bark layer (docs/specs/SAWMILL_LAYERS.md).

Physics: oak bark is the dead outer bark (rhytidome, fissured) over a few mm of inner bark, the living phloem, which
sits on the cambium. Fresh inner bark is wet, so in CT it is a band denser than the wood under it, as thick as the
phloem (about 2-6 mm in oak), following the bark line all round. It dries fast once the log is cut: on stored logs it
shrinks to a thin, dark line or vanishes. The released labels keep the bark layer's inner edge at the outer-bark /
inner-bark boundary, so the phloem is labelled wood (and the models sometimes call its bright band "knot").

Per slab: the slab is unwrapped below the inner bark edge (`sapwood.unwrap`, the edge followed closely); the band's
foot is the cheapest closed path of lighter-above steps (`sapwood.boundary`, sign +1) BAND_MM below the edge; the band
counts as visible at an angle where the step is at least VISIBLE_Z ring variations, the band is denser than the wood
under it by at least MIN_HU, and both hold over at least MIN_RUN_DEG of arc. (On DUB_2, 2026-11-29: the band is about
5-6 mm thick and 180 HU denser than the wood; a threshold in ring variations hid it where the rings are strong.)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import ndimage as ndi

from wood_seg.analysis import sapwood as sw

BAND_MM = (2.0, 9.0)      # where the band's foot may lie (a foot within 2 mm is a lifted bark's rim on its gap)
HALF_MM = 1.25            # the step's half window
SMOOTH_DEG = 6.0
MAX_JUMP_MM = 0.25        # between columns (0.5 degrees apart)
VISIBLE_Z = 1.5
MIN_HU = 60.0             # the band at least this much denser than the wood under it (HU: strong rings must not hide it)
MIN_RUN_DEG = 10.0
WOOD_BELOW_MM = (2.0, 8.0)    # the wood the band is compared with: this far under its foot
N_HARM = 90               # the edge is followed more closely than for the dry band (features over 4 degrees)


def band(s: "sw.Strip", prior: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Per column: the band's foot (mm below the edge), the step there (ring variations), the contrast of the band
    (mean grey above its foot minus the wood WOOD_BELOW_MM under it, ring variations) and whether it is visible."""
    foot, z = sw.boundary(s, prior=prior, search=BAND_MM, sign=+1, half_mm=HALF_MM, smooth_deg=SMOOTH_DEG,
                          max_jump_mm=MAX_JUMP_MM)
    g = sw._angular_nanmean(np.where(s.wood, s.grey, np.nan), max(1, int(round(SMOOTH_DEG / (360.0 / sw.N_COLS)))))
    rv = sw.ring_variation(s)
    rv = rv if np.isfinite(rv) and rv > 0 else 1.0
    d = s.depth[:, None]
    above = (d >= 0) & (d < foot[None, :])
    below = (d >= foot[None, :] + WOOD_BELOW_MM[0]) & (d < foot[None, :] + WOOD_BELOW_MM[1])
    with np.errstate(all="ignore"):
        ga = np.nansum(np.where(above, g, 0), 0) / np.sum(above & np.isfinite(g), 0)
        gb = np.nansum(np.where(below, g, 0), 0) / np.sum(below & np.isfinite(g), 0)
    contrast = (ga - gb) / rv
    ok = (z >= VISIBLE_Z) & ((ga - gb) >= MIN_HU)
    k = max(1, int(round(MIN_RUN_DEG / (360.0 / sw.N_COLS))))
    vis = ndi.binary_opening(np.concatenate([ok, ok, ok]), np.ones(k, bool))[len(ok): 2 * len(ok)]
    return {"foot": foot, "z": z, "contrast": contrast, "visible": vis, "grey_above": ga, "grey_below": gb, "rv": rv}


def thickness(b: Dict[str, np.ndarray]) -> np.ndarray:
    """The inner bark's thickness per column: the foot where visible, 0 elsewhere."""
    return np.where(b["visible"], b["foot"], 0.0)
