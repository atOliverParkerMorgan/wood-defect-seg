"""The thin air seam between attached bark and the wood, labelled per log as the author draws it (round 7).

The author's round-5 answer keeps the gap under lifting bark as air (Background). On some logs they now draw the thin
seam between bark that is still attached and the wood as Insect damage (DUB_16/17/18/22/40, the logs with the dark
band under the bark: galleries along the cambium) or as Crack (DUB_21/30: a clean split along the cambium).
`configs/rulings/seam.json` names the class per log; on every other log the seam stays air.

A seam voxel is Background within SEAM_WOOD_MM of wood (Healthy wood or Knot) and SEAM_BARK_MM of Bark in its
cross-section, the two distances summing to at most SEAM_W_MM, with the nearest wood and the nearest bark on opposite
sides of it (the angle between the two directions at least SEAM_ANGLE_DEG): air sandwiched between the bark and the
wood. A wider gap is bark lifting away, and stays air. The air in an outer bark furrow whose bottom is thin over the
wood is near both too, but the bark and the wood lie on the same side of it (the furrow's bottom, or its walls at right
angles to the wood), so it stays air. Bark specks under SEAM_MIN_BARK_MM2 in the cross-section do not make a seam.

Round 9 (2026-12-01): a seam is a sheet along the boundary. The rule alone left about 6,500 pieces under 5 mm3 per seam
log (DUB_16/17/18/22 as Insect, DUB_21 2,600 as Crack): single voxels of partial-volume air where bark and wood touch,
about 5 % of the seam's volume and nearly all of its pieces. Seam voxels in a 3-D piece (26-connected, together with
the labels of the seam's class they touch) under SEAM_MIN_MM3 stay air; the author's drawn lines still take the dark
voxels along them (the pins run after this rule).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

BACKGROUND, WOOD, KNOT, BARK = 0, 1, 2, 4
SEAM_WOOD_MM = 2.0
SEAM_BARK_MM = 2.0
SEAM_W_MM = 3.0
SEAM_ANGLE_DEG = 120.0
SEAM_MIN_BARK_MM2 = 10.0
SEAM_MIN_MM3 = 5.0
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "seam.json"
CLASSES = {"Insect damage": 6, "Crack": 5}
PARAMS = dict(SEAM_WOOD_MM=SEAM_WOOD_MM, SEAM_BARK_MM=SEAM_BARK_MM, SEAM_W_MM=SEAM_W_MM,
              SEAM_ANGLE_DEG=SEAM_ANGLE_DEG, SEAM_MIN_BARK_MM2=SEAM_MIN_BARK_MM2, SEAM_MIN_MM3=SEAM_MIN_MM3)


def read_ruling(case: str, path: Path = RULINGS) -> Optional[int]:
    """The seam's class on *case* (label id), or None when the log has no seam ruling."""
    if not Path(path).exists():
        return None
    entry = json.loads(Path(path).read_text()).get("logs", {}).get(case)
    return CLASSES[entry["class"]] if entry else None


def mask(labels: np.ndarray, zooms: Sequence[float], axis: int) -> np.ndarray:
    """The seam voxels (module doc), slice by slice across *axis*."""
    from wood_seg.annotation.bark.pipeline import slice_of

    sp = np.array([float(z) for k, z in enumerate(zooms) if k != axis])
    min_px = SEAM_MIN_BARK_MM2 / float(np.prod(sp))
    cos_max = float(np.cos(np.deg2rad(SEAM_ANGLE_DEG)))
    out = np.zeros(labels.shape, bool)
    for z in range(labels.shape[axis]):
        L = np.asarray(slice_of(labels, axis, z))
        air = L == BACKGROUND
        bark = L == BARK
        if not (air.any() and bark.any()):
            continue
        cc, n = ndi.label(bark)
        if n:
            size = np.bincount(cc.ravel())
            bark = (size >= min_px)[cc] & bark
        wood = np.isin(L, (WOOD, KNOT))
        if not (bark.any() and wood.any()):
            continue
        dw, iw = ndi.distance_transform_edt(~wood, sampling=sp, return_indices=True)
        db, ib = ndi.distance_transform_edt(~bark, sampling=sp, return_indices=True)
        m = air & (dw <= SEAM_WOOD_MM) & (db <= SEAM_BARK_MM) & (dw + db <= SEAM_W_MM)
        if m.any():
            p = np.argwhere(m)
            vw = (iw[:, m].T - p) * sp
            vb = (ib[:, m].T - p) * sp
            cos = (vw * vb).sum(1) / (np.linalg.norm(vw, axis=1) * np.linalg.norm(vb, axis=1))
            m[tuple(p[cos > cos_max].T)] = False
        if m.any():
            idx = [slice(None)] * 3
            idx[axis] = z
            out[tuple(idx)] = m
    return out


def apply(labels: np.ndarray, zooms: Sequence[float], axis: int, cls: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """The labels with the seam as *cls* (its pieces under SEAM_MIN_MM3 left air), and the voxel counts."""
    m = mask(labels, zooms, axis)
    out = np.array(labels, np.uint8, copy=True)
    n_all = int(m.sum())
    if m.any():
        lab, k = ndi.label(m | (labels == cls), np.ones((3, 3, 3), bool))
        vol = np.bincount(lab.ravel(), minlength=k + 1) * float(np.prod(zooms))
        small = vol < SEAM_MIN_MM3
        small[0] = False
        m &= ~small[lab]
        del lab
    out[m] = cls
    return out, {"seam_vox": int(m.sum()), "seam_class": int(cls), "speck_vox": n_all - int(m.sum())}
