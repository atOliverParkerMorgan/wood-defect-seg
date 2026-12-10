"""Segmentation metrics: per-class Dice / IoU (core) and optional HD95 / ASSD.

Boundary metrics use scipy's exact Euclidean distance transform with the volume's
physical spacing — no heavy extra dependency — so the anisotropic axes are handled
correctly. They are opt-in (``surface=True``) since they are slower than overlap metrics.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from wood_seg import config

PathLike = Union[str, Path]


def _counts(pred: np.ndarray, gt: np.ndarray, c: int):
    p = pred == c
    g = gt == c
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    return tp, fp, fn


def dice_from_counts(tp: int, fp: int, fn: int) -> float:
    """Dice from voxel counts: 2tp / (2tp + fp + fn), NaN when the class is in neither mask."""
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else math.nan


def dice_iou_per_class(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Dict[int, dict]:
    out: Dict[int, dict] = {}
    for c in range(num_classes):
        tp, fp, fn = _counts(pred, gt, c)
        d_denom = 2 * tp + fp + fn
        i_denom = tp + fp + fn
        out[c] = {
            "dice": (2 * tp / d_denom) if d_denom > 0 else math.nan,
            "iou": (tp / i_denom) if i_denom > 0 else math.nan,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return out


def _symmetric_surface_distances(a: np.ndarray, b: np.ndarray, spacing):
    from scipy.ndimage import binary_erosion, distance_transform_edt

    a = a.astype(bool)
    b = b.astype(bool)
    if not a.any() or not b.any():
        return None

    # Crop to the tight bounding box of (a | b) before the O(volume) erosions + exact
    # EDTs below. Neither mask has any True voxel outside this box, so erosion's
    # zero-padded border behaves identically to running on the full array (this is
    # exact, not an approximation) -- for a rare class on a full CT volume (e.g. rot or
    # insect damage, well under 1% of voxels) this turns a full-volume EDT into one over
    # a small crop.
    coords = np.argwhere(a | b)
    lo, hi = coords.min(axis=0), coords.max(axis=0) + 1
    sl = tuple(slice(lo_i, hi_i) for lo_i, hi_i in zip(lo, hi))
    a, b = a[sl], b[sl]

    a_border = a ^ binary_erosion(a)
    b_border = b ^ binary_erosion(b)
    dt_to_b = distance_transform_edt(~b_border, sampling=spacing)
    dt_to_a = distance_transform_edt(~a_border, sampling=spacing)
    return np.concatenate([dt_to_b[a_border], dt_to_a[b_border]])


def surface_metrics(pred: np.ndarray, gt: np.ndarray, c: int, spacing) -> dict:
    d = _symmetric_surface_distances(pred == c, gt == c, spacing)
    if d is None or d.size == 0:
        return {"hd95": math.nan, "assd": math.nan}
    return {"hd95": float(np.percentile(d, 95)), "assd": float(d.mean())}


def evaluate_pair(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int = None,
    spacing: Optional[Sequence[float]] = None,
    surface: bool = False,
) -> dict:
    num_classes = num_classes or config.NUM_CLASSES
    keep = gt != config.IGNORE_LABEL
    if keep.all():
        res = dice_iou_per_class(pred, gt, num_classes)
    else:
        res = dice_iou_per_class(pred[keep], gt[keep], num_classes)
    if surface and spacing is not None:
        # Blank the ignored voxels in both masks so the two surfaces are cut at the same plane.
        pred_s = pred if keep.all() else np.where(keep, pred, 255)
        gt_s = gt if keep.all() else np.where(keep, gt, 255)
        for c in range(num_classes):
            res[c].update(surface_metrics(pred_s, gt_s, c, spacing))
    fg = [res[c]["dice"] for c in range(1, num_classes) if not math.isnan(res[c]["dice"])]
    return {
        "per_class": {config.CLASS_NAMES[c]: res[c] for c in range(num_classes)},
        "mean_fg_dice": float(np.mean(fg)) if fg else math.nan,
    }


def _mean_over_cases(cases: Dict[str, dict], class_name: str, metric: str) -> float:
    """Mean of *metric* for one class over the cases where that class is defined.

    A class absent from both prediction and reference scores NaN for that case (see
    ``dice_iou_per_class``); those cases are skipped instead of counted as zero.
    """
    vals = [
        case["per_class"][class_name][metric]
        for case in cases.values()
        if class_name in case["per_class"]
        and metric in case["per_class"][class_name]
        and not math.isnan(case["per_class"][class_name][metric])
    ]
    return float(np.mean(vals)) if vals else math.nan


def evaluate_folder(
    pred_dir: PathLike,
    gt_dir: PathLike,
    output: Optional[PathLike] = None,
    surface: bool = False,
) -> dict:
    import nibabel as nib

    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    cases = {}
    for pred_path in sorted(pred_dir.glob("*.nii.gz")):
        case_id = pred_path.name[: -len(".nii.gz")]
        gt_path = gt_dir / f"{case_id}.nii.gz"
        if not gt_path.exists():
            continue
        pnii, gnii = nib.load(str(pred_path)), nib.load(str(gt_path))
        pred = np.asarray(pnii.dataobj).astype(np.uint8)
        gt = np.asarray(gnii.dataobj).astype(np.uint8)
        if pred.shape != gt.shape:
            # Silently comparing mismatched grids would produce a plausible-looking
            # score from misaligned voxels, so refuse the case instead.
            print(f"[evaluate] {case_id}: SKIP, shape {pred.shape} != reference {gt.shape}")
            continue
        # Spacing from the REFERENCE: it defines the physical geometry the distances are
        # measured in, and a prediction written with a rebuilt header may disagree.
        spacing = tuple(float(z) for z in gnii.header.get_zooms()[:3]) if surface else None
        cases[case_id] = evaluate_pair(pred, gt, config.NUM_CLASSES, spacing, surface)

    # Aggregate each class ACROSS cases first, then average over classes. The other order
    # (averaging each case's own mean_fg_dice) is not comparable between cases, because
    # evaluate_pair averages only the classes present in that case: a case without insect
    # damage is averaged over 5 classes and one with it over 6, so the per-case means are
    # not the same quantity. scripts/collect_results.py documents the same hazard for
    # nnU-Net's own summaries. This also gives HD95/ASSD a home -- evaluate_pair computed
    # them per case and nothing ever aggregated them.
    fg_names = [config.CLASS_NAMES[c] for c in range(1, config.NUM_CLASSES)]
    metric_names = ["dice", "iou"] + (["hd95", "assd"] if surface else [])
    per_class = {}
    for name in fg_names:
        entry = {m: _mean_over_cases(cases, name, m) for m in metric_names}
        entry["n_cases"] = sum(
            1 for case in cases.values()
            if name in case["per_class"] and not math.isnan(case["per_class"][name]["dice"])
        )
        per_class[name] = entry

    class_dice = [per_class[n]["dice"] for n in fg_names if not math.isnan(per_class[n]["dice"])]
    case_avg = [c["mean_fg_dice"] for c in cases.values() if not math.isnan(c["mean_fg_dice"])]
    summary = {
        "cases": cases,
        "per_class": per_class,
        "mean_fg_dice": float(np.mean(class_dice)) if class_dice else math.nan,
        # Kept for comparison with figures produced before the aggregation order was
        # fixed, and with nnU-Net's own summaries, which average the same way.
        "mean_fg_dice_case_averaged": float(np.mean(case_avg)) if case_avg else math.nan,
    }
    if output:
        Path(output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[evaluate] wrote {output}")
    return summary
