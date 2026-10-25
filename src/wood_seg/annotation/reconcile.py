"""Defects that touch decided as one object: the last step of the background step (review 2, 2026-10-25).

The user's review of the 2026-10-19 release found crack and insect damage touching (DUB_14), rot taken for crack
(DUB_9, DUB_15) and crack for rot (DUB_10, DUB_13), and cracks along the edge of rot (DUB_8). Steps, on the final labels
after the void step:

1. Insect damage and crack never touch (the user, 2026-10-25). A 26-connected object of insect and crack voxels that
   holds both is one object: Crack when it runs at least UNIFY_ALONG_MM along the log (a check or shake: cracks run on
   for centimetres), else Insect (a gallery network, confined to a few millimetres along the log, whose tips the crack
   redraw called crack). Of the 804 insect components touching a crack on the 31 logs, many kept ones were Y-shaped
   galleries 1-5 mm along the log with red tips; others ring shakes split into crack and insect pieces.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

WOOD, KNOT, ROT, BARK, CRACK, INSECT = 1, 2, 3, 4, 5, 6
S26 = np.ones((3, 3, 3), bool)
UNIFY_ALONG_MM = 15.0
PARAMS = {"unify_along_mm": UNIFY_ALONG_MM}


def unify_insect_crack(labels: np.ndarray, zooms: Sequence[float], axis: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 1: every object of touching insect and crack voxels becomes one class by its length along the log."""
    out = np.array(labels, np.uint8, copy=True)
    both = (out == INSECT) | (out == CRACK)
    stats = {"objects": 0, "to_crack_vox": 0, "to_insect_vox": 0}
    if not both.any():
        return out, stats
    lab, n = ndi.label(both, S26)
    if not n:
        return out, stats
    ins = np.bincount(lab[out == INSECT], minlength=n + 1)
    cra = np.bincount(lab[out == CRACK], minlength=n + 1)
    mixed = np.flatnonzero((ins > 0) & (cra > 0))
    mixed = mixed[mixed > 0]
    if not mixed.size:
        return out, stats
    objs = ndi.find_objects(lab)
    to = np.zeros(n + 1, np.uint8)
    for i in mixed:
        s = objs[i - 1][axis]
        to[i] = CRACK if (s.stop - s.start) * float(zooms[axis]) >= UNIFY_ALONG_MM else INSECT
    t = to[lab]
    go_c = (t == CRACK) & (out == INSECT)
    go_i = (t == INSECT) & (out == CRACK)
    out[go_c] = CRACK
    out[go_i] = INSECT
    stats.update(objects=int(mixed.size), to_crack_vox=int(go_c.sum()), to_insect_vox=int(go_i.sum()))
    return out, stats
