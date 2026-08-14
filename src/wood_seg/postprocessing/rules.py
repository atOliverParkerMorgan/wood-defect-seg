#!/usr/bin/env python3
"""Rule-based postprocessing for wood-defect segmentation predictions.

Label mapping (Dataset001_WoodDefects/dataset.json):
    0 = Background   1 = Healthy wood   2 = Knot   3 = Rot   4 = Bark
    5 = Crack        6 = Insect damage

Five ordered spatial rules clean up systematic confusions the network makes near class
boundaries. The first four are ported unchanged from the thesis pipeline; the largest-
wood-component rule is new: the log body is one contiguous mass of Healthy wood, so any
smaller disconnected Healthy-wood island is a spurious classification, not real wood.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


LABEL_BACKGROUND = 0
LABEL_WOOD = 1
LABEL_KNOT = 2
LABEL_ROT = 3
LABEL_BARK = 4
LABEL_CRACK = 5
LABEL_INSECT = 6

DEFECT_LABELS = {LABEL_KNOT, LABEL_ROT, LABEL_BARK, LABEL_CRACK, LABEL_INSECT}


def _dilated(mask: np.ndarray, voxels: float) -> np.ndarray:
    """Dilate *mask* by *voxels* (rounded) using a 3D cross structure."""
    iterations = max(1, round(voxels))
    struct = ndimage.generate_binary_structure(mask.ndim, 1)
    return ndimage.binary_dilation(mask, structure=struct, iterations=iterations)


def _opened(mask: np.ndarray, voxels: float) -> np.ndarray:
    """Morphologically open *mask* by *voxels* (rounded) using a full (26-connected)
    3D structure -- severs thin single/few-voxel bridges between otherwise-disconnected
    blobs. Full connectivity (rather than `_dilated`'s face-only cross) is needed so
    solid rectangular regions come back with their corners intact: a face-only
    structuring element rounds corners off on erode+dilate, a full one doesn't.
    """
    iterations = max(1, round(voxels))
    struct = ndimage.generate_binary_structure(mask.ndim, mask.ndim)
    return ndimage.binary_opening(mask, structure=struct, iterations=iterations)


def apply_largest_wood_component_rule(
    prediction: np.ndarray, to_label: int = LABEL_BACKGROUND, bridge_break_vx: float = 1.0
) -> np.ndarray:
    """Keep only the largest Healthy-wood connected component; relabel every smaller
    or disconnected one to *to_label*. The log body is one contiguous mass of wood, so
    any other Healthy-wood island is a spurious classification (scan artifact, noise
    near the volume edge), not real wood.

    Connectivity is judged on a copy of the wood mask that's first morphologically
    opened by *bridge_break_vx* voxels: real predictions sometimes have a single-
    voxel-wide misclassified streak bridging the log to an unrelated blob (e.g.
    scanner-bed clutter in a corner of the volume), which raw connected-component
    labeling treats as one component -- silently defeating this rule entirely
    (everything collapses into "the" one component, so nothing gets filtered).
    Opening severs bridges thinner than *bridge_break_vx* while leaving the log's own
    much-thicker cross-section intact.
    """
    wood_mask = prediction == LABEL_WOOD
    if not wood_mask.any():
        return prediction

    opened = _opened(wood_mask, bridge_break_vx) if bridge_break_vx > 0 else wood_mask
    if not opened.any():
        # Everything is thinner than bridge_break_vx (e.g. one thin real object) --
        # fall back to raw connectivity rather than relabeling all wood as spurious.
        opened = wood_mask

    labeled, n_components = ndimage.label(opened)
    if n_components == 0:
        return prediction

    sizes = ndimage.sum(opened, labeled, index=range(1, n_components + 1))
    largest_id = int(np.argmax(sizes)) + 1
    # Single vectorized pass instead of one full-volume `labeled == comp_id` comparison
    # per non-largest component: relabel every wood voxel outside the largest component.
    prediction[wood_mask & (labeled != largest_id)] = to_label
    return prediction


def apply_rot_to_crack_rule(prediction: np.ndarray, rot_crack_distance_vx: float = 2.0) -> np.ndarray:
    """Relabel rot components within rot_crack_distance_vx voxels of crack as crack."""
    rot_mask = prediction == LABEL_ROT
    crack_mask = prediction == LABEL_CRACK
    if not rot_mask.any() or not crack_mask.any():
        return prediction

    crack_neighborhood = _dilated(crack_mask, rot_crack_distance_vx)
    labeled_rot, n_components = ndimage.label(rot_mask)
    # Vectorized: sum the (0/1) crack-neighborhood mask within each rot component in one
    # pass instead of a full-volume boolean AND + any() per component -- rot can fragment
    # into many small pieces, each of which was previously a separate O(volume) scan.
    index = np.arange(1, n_components + 1)
    touches = ndimage.sum(crack_neighborhood, labeled_rot, index=index) > 0
    keep = np.zeros(n_components + 1, dtype=bool)
    keep[1:] = touches
    prediction[keep[labeled_rot]] = LABEL_CRACK
    return prediction


def apply_background_to_rot_rule(prediction: np.ndarray, bg_max_size_vx: int = 50_000) -> np.ndarray:
    """Relabel small background components adjacent to rot as rot.

    The size cap protects the large exterior background from being consumed.
    """
    bg_mask = prediction == LABEL_BACKGROUND
    rot_mask = prediction == LABEL_ROT
    if not bg_mask.any() or not rot_mask.any():
        return prediction

    rot_dilated = ndimage.binary_dilation(rot_mask)
    labeled_bg, n_components = ndimage.label(bg_mask)
    # Vectorized equivalent of the old per-component loop (full-volume `labeled == id`,
    # `.sum()`, and `& rot_dilated` for every one of potentially many small background
    # components): component sizes and adjacency-to-rot counts in two single passes.
    index = np.arange(1, n_components + 1)
    sizes = ndimage.sum(bg_mask, labeled_bg, index=index)
    touches = ndimage.sum(rot_dilated, labeled_bg, index=index) > 0
    qualifies = (sizes <= bg_max_size_vx) & touches
    keep = np.zeros(n_components + 1, dtype=bool)
    keep[1:] = qualifies
    prediction[keep[labeled_bg]] = LABEL_ROT
    return prediction


def apply_crack_to_background_rule(
    prediction: np.ndarray,
    crack_bark_distance_vx: float = 10.0,
    crack_bark_fraction: float = 0.8,
) -> np.ndarray:
    """Relabel crack components with >= crack_bark_fraction of voxels near bark as background."""
    crack_mask = prediction == LABEL_CRACK
    bark_mask = prediction == LABEL_BARK
    if not crack_mask.any() or not bark_mask.any():
        return prediction

    near_bark = _dilated(bark_mask, crack_bark_distance_vx)
    labeled_crack, n_components = ndimage.label(crack_mask)
    # Vectorized equivalent of the old per-component loop -- crack readily fragments into
    # many small components, each previously costing a full-volume `labeled == id`,
    # `.sum()`, and `& near_bark` scan.
    index = np.arange(1, n_components + 1)
    sizes = ndimage.sum(crack_mask, labeled_crack, index=index)
    near_bark_counts = ndimage.sum(near_bark, labeled_crack, index=index)
    qualifies = (sizes > 0) & (near_bark_counts / np.maximum(sizes, 1) >= crack_bark_fraction)
    keep = np.zeros(n_components + 1, dtype=bool)
    keep[1:] = qualifies
    prediction[keep[labeled_crack]] = LABEL_BACKGROUND
    return prediction


def apply_enclosed_to_defect_rule(prediction: np.ndarray, max_hole_size_vx: int = 50_000) -> np.ndarray:
    """Fill HW/BG holes enclosed by a defect class in each axial slice."""
    is_hw_or_bg = (prediction == LABEL_BACKGROUND) | (prediction == LABEL_WOOD)
    for lbl in DEFECT_LABELS:
        defect_mask = prediction == lbl
        if not defect_mask.any():
            continue
        filled = defect_mask.copy()
        # These are rare, sparse classes -- most z-slices contain none of a given
        # label at all, and binary_fill_holes on an all-False slice is a no-op (filled
        # already equals defect_mask there from the copy above), so skip calling it.
        # With hundreds of slices x 5 labels this loop was making thousands of scipy
        # calls per volume, almost all wasted -- this was the dominant cost of
        # postprocessing a full-size CT volume.
        nonempty_z = np.flatnonzero(defect_mask.any(axis=(0, 1)))
        for z in nonempty_z:
            filled[:, :, z] = ndimage.binary_fill_holes(defect_mask[:, :, z])
        holes = filled & ~defect_mask & is_hw_or_bg
        if not holes.any():
            continue
        labeled, n = ndimage.label(holes)
        for comp_id in range(1, n + 1):
            comp = labeled == comp_id
            if int(comp.sum()) <= max_hole_size_vx:
                prediction[comp] = lbl
    return prediction


def postprocess(
    prediction: np.ndarray,
    bridge_break_vx: float = 1.0,
    rot_crack_distance_vx: float = 2.0,
    crack_bark_distance_vx: float = 10.0,
    crack_bark_fraction: float = 0.8,
    bg_max_size_vx: int = 50_000,
    enclosed_max_hole_size_vx: int = 50_000,
) -> "tuple[np.ndarray, dict[str, int]]":
    result = prediction.copy()

    apply_largest_wood_component_rule(result, bridge_break_vx=bridge_break_vx)

    apply_rot_to_crack_rule(result, rot_crack_distance_vx=rot_crack_distance_vx)
    apply_crack_to_background_rule(
        result,
        crack_bark_distance_vx=crack_bark_distance_vx,
        crack_bark_fraction=crack_bark_fraction,
    )
    apply_background_to_rot_rule(result, bg_max_size_vx=bg_max_size_vx)

    before_enclosed = result.copy()
    apply_enclosed_to_defect_rule(result, max_hole_size_vx=enclosed_max_hole_size_vx)

    was_non_defect = (before_enclosed == LABEL_BACKGROUND) | (before_enclosed == LABEL_WOOD)
    is_now_defect = ~((result == LABEL_BACKGROUND) | (result == LABEL_WOOD))

    stats = {
        "stray_wood_removed": int(((prediction == LABEL_WOOD) & (result != LABEL_WOOD)).sum()),
        "rot_to_crack": int(((prediction == LABEL_ROT) & (result == LABEL_CRACK)).sum()),
        "crack_to_bg": int(((prediction == LABEL_CRACK) & (result == LABEL_BACKGROUND)).sum()),
        "bg_to_rot": int(((prediction == LABEL_BACKGROUND) & (result == LABEL_ROT)).sum()),
        "enclosed_to_defect": int((was_non_defect & is_now_defect).sum()),
    }
    return result, stats
