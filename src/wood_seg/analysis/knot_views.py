"""Views of single knots for checking them by eye (docs/specs/VALUE_7_12.md, 7.2 and 7.4).

A branch leaves the pith and grows outward, rising along the log, at one azimuth. So the plane through the pith line at
the knot's azimuth (rows = r from the pith, columns = z along the log) contains the knot's axis: a whole knot is one
elongated cone there, fragments of one knot line up along it, a broad ray is a level line at one z. The cross-section
at the knot's insertion shows the knot's round or oval section and its neighbours.

Angles follow `knots._frame`: azimuth = atan2(d_a, d_b) with d_a along the first in-plane axis and d_b along the second.
Volumes are read one slice at a time (`slice_of`), never copied whole.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.pipeline import slice_of


def radial_plane(vol: np.ndarray, pith: np.ndarray, axis: int, zooms: Sequence[float], az_deg: float,
                 z0: int, z1: int, r_max_mm: float, dr_mm: float = 0.5, order: int = 1, half_width: int = 0
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """(rows = r 0..r_max_mm, cols = slices z0..z1-1) samples of *vol* along the ray from the pith at az_deg.
    half_width > 0: the max (order 0, labels) or mean (order 1) over that many rays each side, 1 degree apart.
    Returns (r in mm, image)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    r = np.arange(0.0, r_max_mm, dr_mm)
    n = vol.shape[axis]
    z0, z1 = max(0, int(z0)), min(n, int(z1))
    out = np.zeros((len(r), max(0, z1 - z0)), np.float32)
    angs = np.radians(az_deg + np.arange(-half_width, half_width + 1))
    for j, z in enumerate(range(z0, z1)):
        if np.isnan(pith[z, 0]):
            continue
        s = np.asarray(slice_of(vol, axis, z))
        vals = []
        for a in angs:
            ya = pith[z, 0] + r * np.sin(a) / sp[0]
            xb = pith[z, 1] + r * np.cos(a) / sp[1]
            vals.append(ndi.map_coordinates(s.astype(np.float32) if order else s, [ya, xb], order=order, cval=0))
        v = np.stack(vals)
        out[:, j] = v.max(0) if order == 0 else v.mean(0)
    return r, out


def section_crop(vol: np.ndarray, axis: int, z: int, centre: Tuple[float, float], half: int) -> Tuple[np.ndarray,
                                                                                                    Tuple[int, int]]:
    """A square crop (2*half) of slice z round centre (voxels), and its top-left corner."""
    s = np.asarray(slice_of(vol, axis, int(z)))
    y0 = int(np.clip(round(centre[0]) - half, 0, max(s.shape[0] - 2 * half, 0)))
    x0 = int(np.clip(round(centre[1]) - half, 0, max(s.shape[1] - 2 * half, 0)))
    return s[y0:y0 + 2 * half, x0:x0 + 2 * half], (y0, x0)
