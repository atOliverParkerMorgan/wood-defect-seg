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
HOLE_MM2 = 4.0          # dark specks in porous bark smaller than this are bark, larger holes are air


def _skimage_new() -> bool:
    import inspect

    from skimage.morphology import remove_small_holes

    return "max_size" in inspect.signature(remove_small_holes).parameters


_NEW_SKIMAGE = _skimage_new()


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
    material: Optional[np.ndarray] = None   # bool, CT above the air threshold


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


def _envelope(log: np.ndarray, spacing: np.ndarray, close_mm: float) -> np.ndarray:
    """The log closed with a disc of radius *close_mm*: bridges rind fissures and crack mouths."""
    r = np.maximum(np.round(close_mm / spacing).astype(int), 1)
    yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1]
    disc = (yy * spacing[0]) ** 2 + (xx * spacing[1]) ** 2 <= close_mm ** 2
    pad = int(r.max()) + 1
    closed = ndimage.binary_closing(np.pad(log, pad), structure=disc)[pad:-pad, pad:-pad]
    return ndimage.binary_fill_holes(closed | log)


def slice_geometry(sl: np.ndarray, thr: float, spacing: Tuple[float, float], step_mm: float = 0.5,
                   frag_mm: float = 10.0, close_mm: float = 5.0) -> Optional[SliceGeometry]:
    """Main log, loose fragments and the outer outline of one cross-section; None if there is no log.

    The outline is that of the log's envelope (closed with a *close_mm* disc): a real rind is full
    of fissures and drying cracks open to the air, and an outline that follows them sends the
    depth profiles in every direction. Bark is still only ever material (see `layer_mask`).
    """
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
    log = _envelope(log, spacing, close_mm) if close_mm > 0 else log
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
    return SliceGeometry(log, fragments, pts / spacing, normals, edt, mat)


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


def ring_profiles(sl: np.ndarray, geom: SliceGeometry, spacing, depth_mm: float = 30.0, dt_mm: float = 0.25,
                  sigma_mm: float = 0.5, rho_mm: float = 1.0) -> np.ndarray:
    """Ring evidence along the profiles: log of gradient energy across the outline over energy along it.

    Taken from the structure tensor of the image, not from the profiles: the outer surface is rough,
    so a fixed depth below it wanders across growth rings. Growth rings run parallel to the surface,
    so in wood the gradient points along the normal (large values); rough bark has no such order
    (about 0). Air is filled with the median grey of the outer 2 mm so the surface edge itself does
    not look like a ring.
    """
    spacing = np.asarray(spacing, dtype=float)
    img = np.asarray(sl, dtype=float)
    shell = geom.log & (geom.edt < 2.0)
    fill = float(np.median(img[shell])) if shell.any() else float(np.median(img[geom.log]))
    solid = geom.material if geom.material is not None else geom.log | geom.fragments
    img = np.where(solid | geom.fragments, img, fill)
    sig = sigma_mm / spacing
    gy = ndimage.gaussian_filter(img, sig, order=(1, 0)) / spacing[0]
    gx = ndimage.gaussian_filter(img, sig, order=(0, 1)) / spacing[1]
    J = [ndimage.gaussian_filter(a, rho_mm / spacing) for a in (gy * gy, gy * gx, gx * gx)]
    t = np.arange(int(round(depth_mm / dt_mm)) + 1) * dt_mm
    pts = geom.outline * spacing
    coords = (pts[:, None, :] + t[None, :, None] * geom.normals[:, None, :]) / spacing
    cr = [coords[..., 0], coords[..., 1]]
    jyy, jyx, jxx = [ndimage.map_coordinates(a, cr, order=1, mode="nearest") for a in J]
    ny, nx = geom.normals[:, :1], geom.normals[:, 1:]
    jnn = ny * ny * jyy + 2 * ny * nx * jyx + nx * nx * jxx
    jtt = nx * nx * jyy - 2 * ny * nx * jyx + ny * ny * jxx
    eps = 1e-6 * float(np.mean(jnn + jtt)) + 1e-12
    return np.log((jnn + eps) / (jtt + eps)).astype(np.float32)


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
    if geom.material is not None:
        # Air inside the envelope (fissures, gaps under bark plates) is never bark, but porous bark
        # has specks darker than the air threshold: holes under HOLE_MM2 count as material.
        from skimage.morphology import remove_small_holes

        px = max(int(np.ceil(HOLE_MM2 / float(np.prod(spacing)))), 1)
        solid = remove_small_holes(geom.material, max_size=px) if _NEW_SKIMAGE else \
            remove_small_holes(geom.material, area_threshold=px)
        m &= solid | geom.fragments
    return m
