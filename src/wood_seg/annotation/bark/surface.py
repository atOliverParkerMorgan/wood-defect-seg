"""Per slice: the log's outer outline, depth profiles along the inward normals, and back-projection.

Depth is measured from the outline (the half-way contour between material and air). The EDT of the
log mask measures from the centres of the air pixels, so it is shifted by half a pixel to match.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

STRUCT8 = np.ones((3, 3), dtype=bool)
MIN_LOG_VOXELS = 100


def air_threshold(ct: np.ndarray, max_samples: int = 2_000_000) -> Optional[float]:
    """Otsu threshold between air and material over a strided sample; None for a constant volume."""
    from skimage.filters import threshold_otsu

    flat = np.asarray(ct).ravel(order="K")
    sample = flat[:: max(flat.size // max_samples, 1)]
    if sample.min() == sample.max():
        return None
    return float(threshold_otsu(sample))


@dataclass
class SliceGeometry:
    log: np.ndarray        # bool, main log, holes filled
    fragments: np.ndarray  # bool, loose pieces near the log (bark)
    outline: np.ndarray    # N x 2 (row, col) voxel coordinates, closed, spaced step_mm apart
    normals: np.ndarray    # N x 2 unit inward normals, in mm space (row, col)
    edt: np.ndarray        # depth below the outline in mm, inside `log`


def _outline(log: np.ndarray, spacing: Sequence[float], step_mm: float) -> Optional[np.ndarray]:
    from skimage.measure import find_contours

    contours = find_contours(np.pad(log, 1).astype(float), 0.5)
    if not contours:
        return None
    c = (max(contours, key=len) - 1) * spacing                     # mm, undo the padding
    if not np.allclose(c[0], c[-1]):
        c = np.vstack([c, c[:1]])
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    n = int(round(arc[-1] / step_mm))
    if n < 8:
        return None
    s = np.arange(n) * arc[-1] / n
    return np.stack([np.interp(s, arc, c[:, 0]), np.interp(s, arc, c[:, 1])], axis=1)


def _inward_normals(pts_mm: np.ndarray, log: np.ndarray, spacing, step_mm: float) -> np.ndarray:
    tangent = (np.roll(pts_mm, -1, axis=0) - np.roll(pts_mm, 1, axis=0)) / 2
    w = 2 * max(int(round(2.0 / step_mm)), 1) + 1                   # +-2 mm of arc
    tangent = ndimage.uniform_filter1d(tangent, w, axis=0, mode="wrap")
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    probe = np.rint((pts_mm + normal) / spacing).astype(int)
    probe = np.clip(probe, 0, np.array(log.shape) - 1)
    if log[probe[:, 0], probe[:, 1]].mean() < 0.5:
        normal = -normal
    return normal


def slice_geometry(sl: np.ndarray, thr: float, spacing: Tuple[float, float], step_mm: float = 0.5,
                   frag_mm: float = 10.0) -> Optional[SliceGeometry]:
    """Main log, loose fragments and the outer outline of one cross-section; None if there is no log."""
    spacing = np.asarray(spacing, dtype=float)
    mat = sl > thr
    lab, k = ndimage.label(mat, structure=STRUCT8)
    if not k:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    log = ndimage.binary_fill_holes(lab == int(np.argmax(sizes)))
    if log.sum() < MIN_LOG_VOXELS:
        return None
    pts = _outline(log, spacing, step_mm)
    if pts is None:
        return None
    normals = _inward_normals(pts, log, spacing, step_mm)

    fragments = np.zeros_like(log)
    rest, kr = ndimage.label(mat & ~log, structure=STRUCT8)
    if kr:
        idx = np.arange(1, kr + 1)
        dist = ndimage.distance_transform_edt(~log, sampling=spacing)
        near = ndimage.minimum(dist, rest, idx) <= frag_mm
        darker = ndimage.median(sl, rest, idx) <= np.median(sl[log & mat])
        fragments = np.isin(rest, idx[near & darker])

    edt = ndimage.distance_transform_edt(log, sampling=spacing)
    edt = np.where(log, np.maximum(edt - spacing.mean() / 2, 0.0), 0.0)
    return SliceGeometry(log, fragments, pts / spacing, normals, edt)


def profiles(sl: np.ndarray, geom: SliceGeometry, spacing, depth_mm: float = 30.0, dt_mm: float = 0.25,
             order: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """`P[s, t]`: *sl* sampled along the inward normal of outline point s at depth t; and validity.

    A sample is invalid when its depth below the outline (EDT) differs from t by more than 1 mm:
    past a concavity's medial axis it is nearer to another part of the outline.
    """
    spacing = np.asarray(spacing, dtype=float)
    t = np.arange(int(round(depth_mm / dt_mm)) + 1) * dt_mm
    pts = geom.outline * spacing
    coords = (pts[:, None, :] + t[None, :, None] * geom.normals[:, None, :]) / spacing
    cr = [coords[..., 0], coords[..., 1]]
    P = ndimage.map_coordinates(np.asarray(sl, dtype=np.float32), cr, order=order, mode="nearest")
    edt = ndimage.map_coordinates(geom.edt, cr, order=1, mode="constant", cval=-10.0)
    valid = np.abs(edt - t[None, :]) <= 1.0
    return P.astype(np.float32), valid


def layer_mask(geom: SliceGeometry, depth_mm: np.ndarray, spacing, max_depth_mm: float = 20.0) -> np.ndarray:
    """Log voxels no deeper than the bark depth of their nearest outline point, plus all fragments."""
    from scipy.spatial import cKDTree

    spacing = np.asarray(spacing, dtype=float)
    depth_mm = np.asarray(depth_mm, dtype=float)
    m = geom.fragments.copy()
    dmax = min(float(depth_mm.max(initial=0.0)), max_depth_mm)
    if dmax <= 0:
        return m
    cand = geom.log & (geom.edt <= dmax)
    rc = np.argwhere(cand)
    _, idx = cKDTree(geom.outline * spacing).query(rc * spacing)
    d = depth_mm[idx]
    keep = (d > 0) & (geom.edt[cand] <= d)
    m[rc[keep, 0], rc[keep, 1]] = True
    return m
