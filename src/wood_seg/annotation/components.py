"""Connected components of each reviewable class across voters, with features for the filter."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

from wood_seg import config
from wood_seg.annotation.consensus import class_votes
from wood_seg.annotation.volumes import LABEL_BACKGROUND, LABEL_BARK, LABEL_WOOD, LogGeometry

STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def label_class(voters: Sequence[np.ndarray], cls: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Components of the voxels that ANY voter assigns to *cls*.

    Using the union rather than the majority keeps defects that only one model found in play
    as review candidates. Labelling is deterministic, so component ids are stable between the
    extraction run and the later apply run.
    """
    votes = class_votes(voters, cls)
    lab, n = ndimage.label(votes > 0, structure=STRUCT26)
    return votes, lab, int(n)


def bbox_slices(rec: dict) -> tuple:
    return tuple(slice(a, b) for a, b in rec["bbox"])


def _padded(sl: tuple, shape: Sequence[int], pad: int) -> tuple:
    return tuple(slice(max(s.start - pad, 0), min(s.stop + pad, dim)) for s, dim in zip(sl, shape))


def extract(
    case: str,
    cls: int,
    voters: Sequence[np.ndarray],
    consensus: np.ndarray,
    ct: np.ndarray,
    zooms: Sequence[float],
    geom: LogGeometry,
    wood: Tuple[float, float],
    main_fraction: float = 0.1,
) -> Tuple[List[dict], np.ndarray]:
    """One feature record per component of *cls*; also returns the component label array.

    Bark components holding at least *main_fraction* of all bark voxels are the log's bark
    shell and are marked ``is_main``: they are kept and never reviewed.
    """
    votes, lab, n = label_class(voters, cls)
    if n == 0:
        return [], lab
    n_voters = len(voters)
    index = np.arange(1, n + 1)
    n_vox = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    vote_sum = ndimage.sum_labels(votes, lab, index)
    vote_max = ndimage.maximum(votes, lab, index)
    core = ndimage.sum_labels(votes.astype(np.uint16) * 2 > n_voters, lab, index)
    ct_mean = ndimage.mean(ct, lab, index)
    ct_std = ndimage.standard_deviation(ct, lab, index)
    slices = ndimage.find_objects(lab)
    voxel_mm3 = float(np.prod(zooms))
    total = float(n_vox.sum())
    wood_med, wood_scale = wood
    name = config.CLASS_NAMES[cls]

    records = []
    for k in range(1, n + 1):
        sl = slices[k - 1]
        nv = int(n_vox[k - 1])
        ext = [(s.stop - s.start) * z for s, z in zip(sl, zooms)]
        along = ext[geom.axis]
        cross = max(e for i, e in enumerate(ext) if i != geom.axis)
        rec = {
            "id": f"{case}|{cls}|{k}",
            "case": case,
            "cls": cls,
            "cls_name": name,
            "k": k,
            "n_vox": nv,
            "vol_mm3": nv * voxel_mm3,
            "log_vol": math.log10(max(nv * voxel_mm3, 1e-6)),
            "n_voters": n_voters,
            "vote_mean": float(vote_sum[k - 1]) / (nv * n_voters),
            "vote_max_frac": float(vote_max[k - 1]) / n_voters,
            "core_frac": float(core[k - 1]) / nv,
            "ct_norm": (float(ct_mean[k - 1]) - wood_med) / wood_scale,
            "ct_std_norm": float(ct_std[k - 1]) / wood_scale,
            "along_log_mm": along,
            "cross_mm": cross,
            "elongation": max(ext) / max(min(ext), min(zooms)),
            "fill": nv / float(np.prod([s.stop - s.start for s in sl])),
            "bbox": [[int(s.start), int(s.stop)] for s in sl],
            "is_main": bool(cls == LABEL_BARK and nv >= main_fraction * total),
        }
        if rec["is_main"]:
            centre = [(s.start + s.stop) / 2 for s in sl]
            rec.update(ct_contrast_norm=math.nan, shell_bg=math.nan, shell_wood=math.nan,
                       shell_bark=math.nan, shell_defect=math.nan)
        else:
            pad = _padded(sl, lab.shape, 2)
            comp = lab[pad] == k
            shell = ndimage.binary_dilation(comp, STRUCT26, iterations=2) & ~comp
            ctx = consensus[pad][shell]
            m = max(ctx.size, 1)
            shell_bg = float((ctx == LABEL_BACKGROUND).sum()) / m
            shell_wood = float((ctx == LABEL_WOOD).sum()) / m
            shell_bark = float((ctx == LABEL_BARK).sum()) / m
            ring = ct[pad][shell]
            contrast = (float(ring.mean()) - float(ct_mean[k - 1])) / wood_scale if ring.size else math.nan
            centre = list(np.asarray(ndimage.center_of_mass(comp)) + [p.start for p in pad])
            rec.update(ct_contrast_norm=contrast, shell_bg=shell_bg, shell_wood=shell_wood,
                       shell_bark=shell_bark, shell_defect=max(0.0, 1.0 - shell_bg - shell_wood - shell_bark))
        rec["centroid"] = [float(c) for c in centre]
        rec["r_norm"] = geom.radial_position(centre)
        records.append(rec)
    return records, lab


def per_class_counts(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Dict[int, List[int]]:
    """True/false positive and false negative voxel counts per class, for pooled Dice."""
    out = {}
    for c in range(num_classes):
        p = pred == c
        g = gt == c
        out[c] = [int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())]
    return out
