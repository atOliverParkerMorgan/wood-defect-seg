"""Standard views of a log for reviewing by eye: one PNG per request item, CT with label outlines over the same CT
without them (scripts/review_kit, docs/REVIEW_KIT.md).

Views (item["view"]):
  section  cross-section at slice z, a square of 2 * half_mm round `center` ([row, col] voxels) or the pith
  radial   the plane through the pith line at az_deg (r from the pith up, z along the log across), slices z0..z1
  long     the plane along the log through the pith at az_deg and az_deg + 180 (r from -r_max to r_max)
  polar    slice z (a slab of `slab` slices) unwrapped round its centre along the inner bark edge: rows = depth below
           that edge (-up_mm .. depth_mm), columns = angle (or the arc a0_deg..a1_deg)
Overlays: the 8-class labels (outlines in the class colour; `classes` picks which), an instance volume (`inst`: the
highlighted id in red, the others yellow) and any uint8 layer (`layer`: each value outlined in its own colour).
Volumes are read one slice at a time (`slice_of`), never copied whole.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from wood_seg.annotation.bark.pipeline import slice_of

CLASS_COL = {1: (90, 200, 90), 2: (255, 150, 30), 3: (230, 60, 230), 4: (60, 200, 230), 5: (255, 40, 40),
             6: (60, 255, 120), 7: (150, 150, 150)}
LAYER_COL = [(255, 255, 0), (0, 200, 255), (255, 80, 200), (120, 255, 120), (255, 140, 0), (180, 120, 255)]
RED, YELLOW = (240, 50, 50), (250, 210, 40)
PX_PER_MM = 4.0
MAX_SIDE = 900


def _grey(img: np.ndarray, window: Optional[Tuple[float, float]] = None) -> np.ndarray:
    a = np.asarray(img, np.float32)
    ok = np.isfinite(a) & (a > -700)
    if window is None:
        window = tuple(np.percentile(a[ok], [1, 99.5])) if ok.sum() > 100 else (-900.0, 400.0)
    lo, hi = window
    a = np.where(np.isfinite(a), a, lo)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def _scale(shape_mm: Tuple[float, float], px_per_mm: Optional[float] = None, max_side: int = MAX_SIDE) -> float:
    s = px_per_mm or PX_PER_MM
    return min(s, max_side / max(shape_mm[0], 1e-6), max_side / max(shape_mm[1], 1e-6))


def _resize(a: np.ndarray, out_shape: Tuple[int, int], order: int) -> np.ndarray:
    z = (out_shape[0] / a.shape[0], out_shape[1] / a.shape[1])
    return ndi.zoom(np.asarray(a, np.float32), z, order=order, mode="nearest")[:out_shape[0], :out_shape[1]]


def _edge(mask: np.ndarray, thick: bool) -> np.ndarray:
    e = mask & ~ndi.binary_erosion(mask)
    return ndi.binary_dilation(e) if thick and mask.sum() > 40 else e


def compose(grey: np.ndarray, mm_per_px: Tuple[float, float], overlays: List[Tuple[np.ndarray, Dict[int, tuple]]],
            title: str, side_by_side: Optional[bool] = None, px_per_mm: Optional[float] = None,
            max_side: int = MAX_SIDE) -> Image.Image:
    """grey (rows, cols) and overlays [(int array of the same shape, {value: colour})] -> one image: the outlined CT
    above (or, for a tall view, left of) the plain CT, scaled to about px_per_mm (PX_PER_MM; no side over max_side),
    with the title and a 10 mm bar."""
    h_mm, w_mm = grey.shape[0] * mm_per_px[0], grey.shape[1] * mm_per_px[1]
    s = _scale((h_mm, w_mm), px_per_mm, max_side)
    if side_by_side is None:
        side_by_side = h_mm > w_mm
    out_shape = (max(8, int(round(h_mm * s))), max(8, int(round(w_mm * s))))
    g = _grey(_resize(grey, out_shape, 1)) if grey.dtype != np.uint8 else grey
    plain = np.repeat(g[..., None], 3, axis=2)
    lined = plain.copy()
    for arr, cols in overlays:
        a = _resize(arr, out_shape, 0).round().astype(np.int64)
        for v, c in cols.items():
            m = a == v
            if m.any():
                lined[_edge(m, thick=True)] = c
    pair = np.concatenate([lined, plain], axis=1 if side_by_side else 0)
    im = Image.new("RGB", (pair.shape[1], pair.shape[0] + 16), "white")
    im.paste(Image.fromarray(pair), (0, 16))
    d = ImageDraw.Draw(im)
    d.text((2, 2), title[:160], fill="black")
    bar = int(round(10 * s))
    y = 16 + out_shape[0] - 6
    d.line([(6, y), (6 + bar, y)], fill=(255, 255, 255), width=3)
    d.line([(6, y), (6 + bar, y)], fill=(0, 0, 0), width=1)
    return im


def _crop(sl: np.ndarray, cy: float, cx: float, hy: int, hx: int, fill) -> np.ndarray:
    pad = np.pad(sl, ((hy, hy), (hx, hx)), constant_values=fill)
    y0, x0 = int(round(cy)), int(round(cx))
    return pad[y0: y0 + 2 * hy, x0: x0 + 2 * hx]


def section(ct, vols: Dict[str, np.ndarray], axis: int, zooms, z: int, center, half_mm: float, slab: int = 1):
    """Crops (grey, {name: crop}) of slice z round center (row, col voxels)."""
    sp = [float(v) for k, v in enumerate(zooms) if k != axis]
    hy, hx = int(round(half_mm / sp[0])), int(round(half_mm / sp[1]))
    h = slab // 2
    n = ct.shape[axis]
    g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(max(0, z - h), min(n, z + h + 1))],
                axis=0)
    out = {k: _crop(np.asarray(slice_of(v, axis, z)), center[0], center[1], hy, hx, 0) for k, v in vols.items()}
    return _crop(g, center[0], center[1], hy, hx, -1000.0), out, (sp[0], sp[1])


def radial(ct, vols: Dict[str, np.ndarray], pith, axis, zooms, az_deg, z0, z1, r_max_mm, r_min_mm: float = 0.0):
    """(rows = r from r_max down to r_min, cols = z) planes of ct and each volume."""
    from wood_seg.analysis.knot_views import radial_plane

    _, G = radial_plane(ct, pith, axis, zooms, az_deg, z0, z1, r_max_mm, half_width=1)
    out = {k: radial_plane(v, pith, axis, zooms, az_deg, z0, z1, r_max_mm, order=0)[1] for k, v in vols.items()}
    k0 = int(r_min_mm / 0.5)
    return G[k0:][::-1], {k: v[k0:][::-1] for k, v in out.items()}, (0.5, float(zooms[axis]))


def long(ct, vols, pith, axis, zooms, az_deg, z0, z1, r_max_mm):
    """The plane through the pith along the log: az_deg above, az_deg + 180 below (rows = r_max .. -r_max)."""
    g1, v1, mm = radial(ct, vols, pith, axis, zooms, az_deg, z0, z1, r_max_mm)
    g2, v2, _ = radial(ct, vols, pith, axis, zooms, az_deg + 180, z0, z1, r_max_mm)
    return (np.concatenate([g1, g2[::-1]], axis=0),
            {k: np.concatenate([v1[k], v2[k][::-1]], axis=0) for k in v1}, mm)


def polar(ct, labels, vols: Dict[str, np.ndarray], axis, zooms, z: int, up_mm: float = 12.0, depth_mm: float = 30.0,
          slab: int = 3, a0_deg: float = 0.0, a1_deg: float = 360.0, d_mm: float = 0.25):
    """Slice z unwrapped along the inner bark edge (`sapwood.edge_radius`): rows = depth below the edge, columns =
    angle a0..a1 sampled at d_mm along the edge."""
    from wood_seg.analysis import sapwood as sw

    sp = [float(v) for k, v in enumerate(zooms) if k != axis]
    L = np.asarray(slice_of(labels, axis, z))
    c, theta, r_edge = sw.edge_radius(L, sp)
    a0, a1 = np.radians(a0_deg), np.radians(a1_deg)
    arc = float(np.mean(r_edge)) * (a1 - a0)
    th = np.linspace(a0, a1, max(16, int(arc / d_mm)), endpoint=False)
    re = np.interp(np.mod(th, 2 * np.pi), theta, r_edge, period=2 * np.pi)
    depth = np.arange(-up_mm, depth_mm, d_mm)
    R = np.clip(re[None, :] - depth[:, None], 0, None)
    yy = (c[0] + R * np.sin(th)[None, :]) / sp[0]
    xx = (c[1] + R * np.cos(th)[None, :]) / sp[1]
    h = slab // 2
    n = ct.shape[axis]
    g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(max(0, z - h), min(n, z + h + 1))],
                axis=0)
    G = ndi.map_coordinates(g, [yy, xx], order=1, cval=-1000.0)
    out = {"labels": ndi.map_coordinates(L, [yy, xx], order=0, cval=0)}
    for k, v in vols.items():
        out[k] = ndi.map_coordinates(np.asarray(slice_of(v, axis, z)), [yy, xx], order=0, cval=0)
    return G, out, (d_mm, d_mm), {"centre_mm": [float(c[0]), float(c[1])], "r_edge_mean_mm": float(np.mean(r_edge))}


def overlays_for(crops: Dict[str, np.ndarray], classes: Sequence[int], highlight: Optional[int] = None,
                 layer_values: Optional[Sequence[int]] = None) -> List[Tuple[np.ndarray, Dict[int, tuple]]]:
    ov = []
    if "labels" in crops:
        ov.append((crops["labels"], {c: CLASS_COL[c] for c in classes}))
    if "inst" in crops:
        a = crops["inst"].astype(np.int64)
        other = np.where((a > 0) & (a != (highlight or -1)), 1, 0)
        ov.append((other, {1: YELLOW}))
        if highlight:
            ov.append(((a == highlight).astype(np.int64), {1: RED}))
    if "layer" in crops:
        vals = layer_values or [int(v) for v in np.unique(crops["layer"]) if v > 0]
        ov.append((crops["layer"], {int(v): LAYER_COL[i % len(LAYER_COL)] for i, v in enumerate(vals)}))
    return ov
