"""Label predicted components against a reference annotation."""
from __future__ import annotations

from typing import List

import numpy as np
from scipy import ndimage

from wood_seg import config
from wood_seg.annotation.components import STRUCT26, bbox_slices
from wood_seg.annotation.volumes import REVIEW_CLASSES


def match(records: List[dict], lab: np.ndarray, gold: np.ndarray, cls: int, voxel_mm3: float,
          tau: float = 0.2, cover: float = 0.5) -> dict:
    """Attach a target decision to each component of *cls* and count reference misses.

    A component counts as real when at least *tau* of it is the same class in the reference,
    or when it covers at least *cover* of some reference component (a correct but bloated
    prediction). Otherwise it is a relabel if half of it is one other defect class, else a
    delete. Reference components no voter touched at all are what no reviewing step can
    recover, so they are reported separately.
    """
    glab, gn = ndimage.label(gold == cls, structure=STRUCT26)
    gsize = np.bincount(glab.ravel(), minlength=gn + 1)
    for rec in records:
        sl = bbox_slices(rec)
        comp = lab[sl] == rec["k"]
        counts = np.bincount(gold[sl][comp].astype(np.int64), minlength=config.NUM_CLASSES)
        frac = counts / max(counts.sum(), 1)
        ids = glab[sl][comp]
        ids = ids[ids > 0]
        best_cover = 0.0
        if ids.size:
            u, c = np.unique(ids, return_counts=True)
            best_cover = float((c / gsize[u]).max())
        keep = frac[cls] >= tau or best_cover >= cover
        if keep:
            target = "keep"
        else:
            other = max((d for d in REVIEW_CLASSES if d != cls), key=lambda d: frac[d])
            target = f"relabel:{other}" if frac[other] >= 0.5 else "delete"
        rec.update(gold_same=float(frac[cls]), gold_cover=best_cover, target=target, y=int(keep),
                   gold_frac={config.CLASS_NAMES[i]: round(float(f), 4) for i, f in enumerate(frac) if f > 0})

    hit = np.bincount(glab[lab > 0].ravel(), minlength=gn + 1) if gn else np.zeros(1, dtype=np.int64)
    missed = [i for i in range(1, gn + 1) if hit[i] == 0]
    return {
        "cls": cls,
        "gold_components": int(gn),
        "missed_components": len(missed),
        "missed_mm3": float(sum(int(gsize[i]) for i in missed) * voxel_mm3),
        "gold_mm3": float(int(gsize[1:].sum()) * voxel_mm3),
    }
