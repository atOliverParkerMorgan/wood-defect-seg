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

    Two-stage: (1) raw connected components -- anything not part of the single largest
    RAW component is unambiguously spurious (never touching the main body at all) and
    is removed outright, exactly like the original rule. (2) That largest raw component
    is itself re-checked via a morphologically opened copy, because real predictions
    sometimes have a single-voxel-wide misclassified streak bridging the log to an
    unrelated blob (e.g. scanner-bed clutter in a corner of the volume) that raw
    connectivity treats as one component -- silently defeating stage 1 (everything
    collapses into "the" one component). Opening severs bridges thinner than
    *bridge_break_vx* while leaving the log's own thicker cross-section as its own
    surviving core.

    Crucially, the opened mask is used ONLY to decide which raw voxels belong to which
    side of that split -- never as the final answer for what counts as "kept". Opening
    is a strict subset of the input (erosion permanently removes anything thinner than
    the structuring element), so a real, rough, but entirely legitimate boundary --
    which is essentially the whole bark/wood surface on a real prediction -- would
    otherwise get silently eroded away and misread as "not the largest component" and
    wiped along with genuine noise. To avoid that, each opened sub-component's own
    natural fringe is restored by growing it back outward by *bridge_break_vx* voxels
    (matching how much erosion removed) before the keep/discard decision is made: this
    fully restores an untouched, single-piece region's real boundary, while a genuine
    bridge -- much longer than *bridge_break_vx* -- mostly stays unclaimed and gets
    discarded with the blob it leads to.
    """
    wood_mask = prediction == LABEL_WOOD
    if not wood_mask.any():
        return prediction

    raw_labeled, raw_n = ndimage.label(wood_mask)
    sizes_raw = ndimage.sum(wood_mask, raw_labeled, index=range(1, raw_n + 1))
    largest_raw_id = int(np.argmax(sizes_raw)) + 1
    largest_raw_mask = raw_labeled == largest_raw_id

    # Stage 1: anything not part of the single largest raw component is unambiguous --
    # it never touched the main body at all, opening isn't even needed to see this.
    prediction[wood_mask & (raw_labeled != largest_raw_id)] = to_label

    # Stage 2: does opening reveal the largest raw component is itself multiple things
    # fused by a thin bridge?
    opened = _opened(largest_raw_mask, bridge_break_vx) if bridge_break_vx > 0 else largest_raw_mask
    if not opened.any():
        # The whole component is thinner than bridge_break_vx (e.g. one thin real
        # object) -- nothing to split, leave it as-is.
        return prediction

    opened_labeled, n_opened = ndimage.label(opened)
    if n_opened <= 1:
        # Opening didn't reveal a hidden split -- leave the raw component untouched
        # rather than shrinking it to the opened footprint.
        return prediction

    sizes_opened = ndimage.sum(opened, opened_labeled, index=range(1, n_opened + 1))
    largest_opened_id = int(np.argmax(sizes_opened)) + 1

    # Restore each opened sub-component's own fringe by growing it back outward,
    # bounded to bridge_break_vx steps and never past the raw component's own extent.
    # Cells a genuine bridge would need many more steps than that to reach stay
    # unclaimed (label 0) and are discarded below along with the blob they lead to.
    iterations = max(1, round(bridge_break_vx))
    struct = ndimage.generate_binary_structure(wood_mask.ndim, wood_mask.ndim)
    labels = opened_labeled.copy()
    for _ in range(iterations):
        unresolved = largest_raw_mask & (labels == 0)
        if not unresolved.any():
            break
        grown = ndimage.grey_dilation(labels, footprint=struct)
        labels[unresolved] = grown[unresolved]

    prediction[largest_raw_mask & (labels != largest_opened_id)] = to_label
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


def apply_crack_in_rot_rule(
    prediction: np.ndarray, rot_dilate_vx: float = 2.0, max_outside_frac: float = 0.1
) -> np.ndarray:
    """Air enclosed in rot is rot (the user's convention, 2026-10-11, replacing the rot-to-crack rule).

    A crack component touching rot becomes rot when at most *max_outside_frac* of it lies outside the
    rot dilated by *rot_dilate_vx* voxels. A crack that continues into sound wood stays crack, and the
    rot around it stays rot.
    """
    rot_mask = prediction == LABEL_ROT
    crack_mask = prediction == LABEL_CRACK
    if not rot_mask.any() or not crack_mask.any():
        return prediction
    near_rot = _dilated(rot_mask, rot_dilate_vx)
    labeled_crack, n_components = ndimage.label(crack_mask)
    sizes = np.bincount(labeled_crack.ravel(), minlength=n_components + 1)
    inside = np.bincount(labeled_crack[near_rot], minlength=n_components + 1)
    enclosed = (inside > 0) & (sizes - inside <= max_outside_frac * sizes)
    enclosed[0] = False
    prediction[enclosed[labeled_crack]] = LABEL_ROT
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
    rot_convention: str = "object",
) -> "tuple[np.ndarray, dict[str, int]]":
    """*rot_convention*: "object" (a rot component touching a crack becomes crack, the thesis rule and
    the default) or "enclosed" (only cracks enclosed in rot become rot; see apply_crack_in_rot_rule)."""
    if rot_convention not in ("object", "enclosed"):
        raise ValueError(f"rot_convention must be 'object' or 'enclosed', not {rot_convention!r}")
    result = prediction.copy()

    apply_largest_wood_component_rule(result, bridge_break_vx=bridge_break_vx)

    if rot_convention == "object":
        apply_rot_to_crack_rule(result, rot_crack_distance_vx=rot_crack_distance_vx)
    apply_crack_to_background_rule(
        result,
        crack_bark_distance_vx=crack_bark_distance_vx,
        crack_bark_fraction=crack_bark_fraction,
    )
    if rot_convention == "enclosed":
        apply_crack_in_rot_rule(result)
    apply_background_to_rot_rule(result, bg_max_size_vx=bg_max_size_vx)

    before_enclosed = result.copy()
    apply_enclosed_to_defect_rule(result, max_hole_size_vx=enclosed_max_hole_size_vx)

    was_non_defect = (before_enclosed == LABEL_BACKGROUND) | (before_enclosed == LABEL_WOOD)
    is_now_defect = ~((result == LABEL_BACKGROUND) | (result == LABEL_WOOD))

    stats = {
        "stray_wood_removed": int(((prediction == LABEL_WOOD) & (result != LABEL_WOOD)).sum()),
        "rot_to_crack": int(((prediction == LABEL_ROT) & (result == LABEL_CRACK)).sum()),
        "crack_to_rot": int(((prediction == LABEL_CRACK) & (result == LABEL_ROT)).sum()),
        "crack_to_bg": int(((prediction == LABEL_CRACK) & (result == LABEL_BACKGROUND)).sum()),
        "bg_to_rot": int(((prediction == LABEL_BACKGROUND) & (result == LABEL_ROT)).sum()),
        "enclosed_to_defect": int((was_non_defect & is_now_defect).sum()),
    }
    return result, stats
