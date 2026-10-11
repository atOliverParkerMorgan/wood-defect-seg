"""Redraw cracks from the CT: the gap (at least half air) and the centre line of sub-voxel cracks, plus a margin."""
from __future__ import annotations

from typing import Optional

import numpy as np

# in-plane neighbour offsets across which a line voxel must be a local maximum: 0, 90, 45, -45 degrees
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def ridge(d: np.ndarray, axis: Optional[int], d_min: float) -> np.ndarray:
    """Voxels at least *d_min* dark that are a local maximum across at least one in-plane direction.

    A crack thinner than a voxel never reaches half air; its darkest line is what remains of it. Local
    maximum: not below either neighbour and above at least one, so a flat dark plateau is no line.
    *axis* is the log axis of a 3-D array (each slice is treated alone), None for a 2-D image.
    """
    d = np.asarray(d, np.float32)
    v = d[None] if axis is None else np.moveaxis(d, axis, 0)
    p = np.pad(v, ((0, 0), (1, 1), (1, 1)), constant_values=np.inf)      # a border voxel never wins
    h, w = v.shape[1:]
    c = p[:, 1:h + 1, 1:w + 1]
    out = np.zeros(v.shape, bool)
    for dy, dx in _DIRS:
        a = p[:, 1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        b = p[:, 1 - dy:h + 1 - dy, 1 - dx:w + 1 - dx]
        out |= (c >= a) & (c >= b) & ((c > a) | (c > b))
    out &= v >= d_min
    return out[0] if axis is None else np.moveaxis(out, 0, axis)
