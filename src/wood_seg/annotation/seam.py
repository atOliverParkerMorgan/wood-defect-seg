"""The thin air seam between attached bark and the wood, labelled per log as the author draws it (round 7).

The author's round-5 answer keeps the gap under lifting bark as air (Background). On some logs they now draw the thin
seam between bark that is still attached and the wood as Insect damage (DUB_16/17/18/22/40, the logs with the dark
band under the bark: galleries along the cambium) or as Crack (DUB_21/30: a clean split along the cambium).
`configs/rulings/seam.json` names the class per log; on every other log the seam stays air.

A seam voxel is Background within SEAM_WOOD_MM of wood (Healthy wood or Knot) and SEAM_BARK_MM of Bark in its
cross-section, the two distances summing to at most SEAM_W_MM: air sandwiched between the bark and the wood. A wider
gap is bark lifting away, and stays air; air open to the outside is farther from one of the two.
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
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "seam.json"
CLASSES = {"Insect damage": 6, "Crack": 5}
PARAMS = dict(SEAM_WOOD_MM=SEAM_WOOD_MM, SEAM_BARK_MM=SEAM_BARK_MM, SEAM_W_MM=SEAM_W_MM)


def read_ruling(case: str, path: Path = RULINGS) -> Optional[int]:
    """The seam's class on *case* (label id), or None when the log has no seam ruling."""
    if not Path(path).exists():
        return None
    entry = json.loads(Path(path).read_text()).get("logs", {}).get(case)
    return CLASSES[entry["class"]] if entry else None


def mask(labels: np.ndarray, zooms: Sequence[float], axis: int) -> np.ndarray:
    """The seam voxels (module doc), slice by slice across *axis*."""
    from wood_seg.annotation.bark.pipeline import slice_of

    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    out = np.zeros(labels.shape, bool)
    for z in range(labels.shape[axis]):
        L = np.asarray(slice_of(labels, axis, z))
        air = L == BACKGROUND
        bark = L == BARK
        if not (air.any() and bark.any()):
            continue
        dw = ndi.distance_transform_edt(~np.isin(L, (WOOD, KNOT)), sampling=sp)
        db = ndi.distance_transform_edt(~bark, sampling=sp)
        m = air & (dw <= SEAM_WOOD_MM) & (db <= SEAM_BARK_MM) & (dw + db <= SEAM_W_MM)
        if m.any():
            idx = [slice(None)] * 3
            idx[axis] = z
            out[tuple(idx)] = m
    return out


def apply(labels: np.ndarray, zooms: Sequence[float], axis: int, cls: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """The labels with the seam as *cls*, and the voxel count."""
    m = mask(labels, zooms, axis)
    out = np.array(labels, np.uint8, copy=True)
    out[m] = cls
    return out, {"seam_vox": int(m.sum()), "seam_class": int(cls)}
