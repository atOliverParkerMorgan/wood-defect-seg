"""Bark labelled along an internal split is not the bark layer, on the logs in configs/rulings/bark_split.json.

DUB_18 (2026-11-30): on some cross-sections near its end the bark layer follows a wide split from the surface through
the pith, as if the split's face were the outside of the log: a 5-8 mm Bark band along the split on 66 slices (1278-1523
and two crack mouths), absent on the slices between, where the CT shows wood with its rings running up to the split. The
release README: Bark is a layer covering the log; a section split by a wide crack is one log and the split is Crack.
The next section of the same stem (DUB_22) carries the same split without bark. The author approved the fix ("apply",
2026-11-30) on its proposal page (scripts/saw/bark_split_fix.py, branch sawmill-layers); this is the same rule.

On the scanned range [start, end):
1. Depth under the log's closed outline: each cross-section's labelled voxels closed over CLOSE_MM and filled, so the
   faces of a split narrower than about twice CLOSE_MM are inside the log; then the 3D distance to outside that.
2. T = the bark layer's own depth on this log (the PCT-th percentile of the Bark depth on cross-sections without Bark
   deeper than PROBE_MM) + MARGIN_MM, at least MIN_T_MM.
3. Bark deeper than T, in 26-connected pieces of MIN_PIECE_MM3 or more, is not the layer. It becomes Crack where it
   touches Crack (the crack's one-voxel margin) or is air (CT below AIR) connected to Crack through such voxels, and
   Healthy wood otherwise: air-dark voxels away from the split (oak's earlywood vessels) stay wood, so no crack specks.
It runs after the seam ruling and before the pins, so the author's pins still win.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

WOOD, BARK, CRACK = 1, 4, 5
CLOSE_MM = 8.0
PROBE_MM = 20.0
PCT = 99.5
MARGIN_MM = 3.0
MIN_T_MM = 15.0
MIN_PIECE_MM3 = 5.0
AIR = -500.0
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "bark_split.json"
PARAMS = dict(CLOSE_MM=CLOSE_MM, PROBE_MM=PROBE_MM, PCT=PCT, MARGIN_MM=MARGIN_MM, MIN_T_MM=MIN_T_MM,
              MIN_PIECE_MM3=MIN_PIECE_MM3, AIR=AIR)


def ruled(case: str, path: Path = RULINGS) -> bool:
    """Whether *case* has a bark-split ruling."""
    if not Path(path).exists():
        return False
    return case in json.loads(Path(path).read_text()).get("logs", {})


def closed_depth(labels: np.ndarray, zooms: Sequence[float], axis: int, close_mm: float = CLOSE_MM) -> np.ndarray:
    """mm from each voxel to the outside of the log's closed outline (step 1)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    it = max(1, int(round(close_mm / min(sp))))
    st = ndi.generate_binary_structure(2, 1)
    solid = np.zeros(labels.shape, bool)
    for z in range(labels.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        sl = labels[tuple(idx)] > 0
        if sl.any():
            solid[tuple(idx)] = ndi.binary_fill_holes(
                ndi.binary_closing(np.pad(sl, it), st, iterations=it)[it:-it, it:-it])
    return ndi.distance_transform_edt(solid, sampling=zooms).astype(np.float32)


def apply(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int,
          start: int = 0, end: int | None = None) -> Tuple[np.ndarray, Dict]:
    """Labels with the deep Bark along splits relabelled (module doc), and stats."""
    end = labels.shape[axis] if end is None else end
    vox = float(np.prod(zooms))
    d = closed_depth(labels, zooms, axis)
    other = tuple(a for a in range(3) if a != axis)
    shape = [1, 1, 1]
    shape[axis] = -1
    in_range = np.zeros(labels.shape[axis], bool)
    in_range[start:end] = True
    in_range = in_range.reshape(shape)
    bark = labels == BARK
    deep_z = (bark & (d > PROBE_MM)).any(axis=other).reshape(shape)
    layer_d = d[bark & ~deep_z & in_range]
    t_layer = float(np.percentile(layer_d, PCT)) if layer_d.size else 0.0
    T = max(MIN_T_MM, t_layer + MARGIN_MM)
    cand = bark & (d > T) & in_range
    del d, deep_z
    comp, n = ndi.label(cand, np.ones((3, 3, 3), bool))
    if n:
        sizes = np.bincount(comp.ravel(), minlength=n + 1) * vox
        keep = sizes >= MIN_PIECE_MM3
        keep[0] = False
        cand = keep[comp]
    del comp
    crack = labels == CRACK
    margin = cand & ndi.binary_dilation(crack, ndi.generate_binary_structure(3, 1))
    grow = (cand & (np.asarray(ct) < AIR)) | margin | crack
    gl, gn = ndi.label(grow, ndi.generate_binary_structure(3, 1))
    touch = np.zeros(gn + 1, bool)
    touch[np.unique(gl[crack])] = True
    touch[0] = False
    to_crack = cand & touch[gl]
    del gl, grow, margin, crack
    to_wood = cand & ~to_crack
    out = labels.copy()
    out[to_wood] = WOOD
    out[to_crack] = CRACK
    zs = np.nonzero(cand.any(axis=other))[0]
    stats = {"T_mm": round(T, 2), "layer_depth_mm": round(t_layer, 2),
             "to_wood_vox": int(to_wood.sum()), "to_crack_vox": int(to_crack.sum()),
             "to_wood_cm3": round(float(to_wood.sum()) * vox / 1000, 3),
             "to_crack_cm3": round(float(to_crack.sum()) * vox / 1000, 3),
             "slices": [int(zs.min()), int(zs.max())] if zs.size else None, "slices_n": int(zs.size)}
    return out, stats
