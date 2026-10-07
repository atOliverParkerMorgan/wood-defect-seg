import math

import numpy as np

from wood_seg.evaluation.metrics import (
    _mean_over_cases,
    _symmetric_surface_distances,
    dice_iou_per_class,
    surface_metrics,
)


def test_dice_iou_perfect_match_is_one():
    vol = np.zeros((6, 6, 6), np.uint8)
    vol[1:4, 1:4, 1:4] = 2
    out = dice_iou_per_class(vol, vol, num_classes=3)
    assert out[2]["dice"] == 1.0
    assert out[2]["iou"] == 1.0
    assert out[2]["fp"] == 0
    assert out[2]["fn"] == 0


def test_dice_iou_absent_class_is_nan():
    pred = np.zeros((5, 5, 5), np.uint8)
    gt = np.zeros((5, 5, 5), np.uint8)
    out = dice_iou_per_class(pred, gt, num_classes=3)
    assert np.isnan(out[1]["dice"])
    assert np.isnan(out[1]["iou"])


def test_mean_over_cases_skips_undefined_and_differs_from_case_averaging():
    """Per-class-across-cases is not the same number as per-case-then-average.

    Case A has both classes; case B lacks the rare one entirely (NaN). Averaging each
    case's own foreground mean weights the two cases equally even though they cover
    different class sets, which is the aggregation order evaluate_folder used to use.
    """
    cases = {
        "A": {"per_class": {"Knot": {"dice": 0.9}, "Rot": {"dice": 0.1}},
              "mean_fg_dice": 0.5},
        "B": {"per_class": {"Knot": {"dice": 0.7}, "Rot": {"dice": math.nan}},
              "mean_fg_dice": 0.7},
    }

    assert _mean_over_cases(cases, "Knot", "dice") == 0.8   # (0.9 + 0.7) / 2
    assert _mean_over_cases(cases, "Rot", "dice") == 0.1    # case B skipped, not zeroed

    per_class_then_classes = (0.8 + 0.1) / 2               # 0.45
    per_case_then_cases = (0.5 + 0.7) / 2                  # 0.60
    assert per_class_then_classes != per_case_then_cases


def test_mean_over_cases_all_undefined_is_nan():
    cases = {"A": {"per_class": {"Rot": {"dice": math.nan}}, "mean_fg_dice": math.nan}}
    assert math.isnan(_mean_over_cases(cases, "Rot", "dice"))


def test_mean_over_cases_missing_metric_is_nan():
    """Surface metrics are absent unless surface=True; that must not raise."""
    cases = {"A": {"per_class": {"Rot": {"dice": 0.5}}, "mean_fg_dice": 0.5}}
    assert math.isnan(_mean_over_cases(cases, "Rot", "hd95"))


def _reference_symmetric_surface_distances(a, b, spacing):
    """The original (pre-crop) full-volume implementation -- ground truth for the
    bounding-box-cropped version now used in metrics.py."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    a = a.astype(bool)
    b = b.astype(bool)
    if not a.any() or not b.any():
        return None
    a_border = a ^ binary_erosion(a)
    b_border = b ^ binary_erosion(b)
    dt_to_b = distance_transform_edt(~b_border, sampling=spacing)
    dt_to_a = distance_transform_edt(~a_border, sampling=spacing)
    return np.concatenate([dt_to_b[a_border], dt_to_a[b_border]])


def test_surface_distances_match_full_volume_reference():
    """The cropped-to-bounding-box implementation must be bit-identical to computing
    the erosion/EDT over the full volume -- this is a small, off-corner class inside a
    much larger volume, the exact case the crop optimizes."""
    rng = np.random.default_rng(0)
    shape = (40, 40, 40)
    spacing = (0.4, 0.4, 0.7)
    pred = np.zeros(shape, dtype=bool)
    gt = np.zeros(shape, dtype=bool)
    # small, off-center, slightly-offset blobs -- far from any volume edge
    pred[10:14, 10:15, 10:13] = True
    gt[11:15, 10:14, 10:14] = True

    got = _symmetric_surface_distances(pred, gt, spacing)
    ref = _reference_symmetric_surface_distances(pred, gt, spacing)
    assert got is not None and ref is not None
    assert np.array_equal(got, ref)


def test_surface_distances_match_reference_when_touching_volume_edge():
    shape = (12, 14, 16)
    spacing = (1.0, 1.0, 1.0)
    pred = np.zeros(shape, dtype=bool)
    gt = np.zeros(shape, dtype=bool)
    pred[0, 0, 0] = True          # touches the volume corner
    gt[-1, -1, -1] = True         # opposite corner

    got = _symmetric_surface_distances(pred, gt, spacing)
    ref = _reference_symmetric_surface_distances(pred, gt, spacing)
    assert np.array_equal(got, ref)


def test_surface_metrics_identical_masks_are_zero():
    vol = np.zeros((10, 10, 10), np.uint8)
    vol[3:6, 3:6, 3:6] = 1
    out = surface_metrics(vol, vol, c=1, spacing=(1.0, 1.0, 1.0))
    assert out["hd95"] == 0.0
    assert out["assd"] == 0.0


def test_surface_metrics_absent_class_is_nan():
    pred = np.zeros((6, 6, 6), np.uint8)
    gt = np.zeros((6, 6, 6), np.uint8)
    out = surface_metrics(pred, gt, c=1, spacing=(1.0, 1.0, 1.0))
    assert np.isnan(out["hd95"])
    assert np.isnan(out["assd"])


def test_evaluate_pair_ignores_label_7():
    from wood_seg.evaluation.metrics import evaluate_pair

    gt = np.ones((6, 6, 10), np.uint8)
    gt[2:4, 2:4, 3:7] = 2
    pred = gt.copy()
    pred[1:3, 1:3, 4:6] = 2                     # a real error inside the valid range
    gt_ign = gt.copy()
    gt_ign[..., :2] = 7
    gt_ign[..., 8:] = 7
    pred_noisy = pred.copy()
    pred_noisy[..., :2] = 5                     # garbage in the ignored ends must not count
    pred_noisy[..., 8:] = 3
    want = evaluate_pair(pred[..., 2:8], gt[..., 2:8])
    got = evaluate_pair(pred_noisy, gt_ign)
    assert got["mean_fg_dice"] == want["mean_fg_dice"]
    assert got["per_class"]["Knot"]["dice"] == want["per_class"]["Knot"]["dice"]


def test_evaluate_pair_surface_metrics_ignore_label_7():
    from wood_seg.evaluation.metrics import evaluate_pair

    gt = np.zeros((20, 20, 60), np.uint8)
    gt[4:16, 4:16, :] = 1
    pred = gt.copy()
    gt[..., :20] = np.where(gt[..., :20] > 0, 7, 0)
    gt[..., 40:] = np.where(gt[..., 40:] > 0, 7, 0)
    res = evaluate_pair(pred, gt, spacing=(1.0, 1.0, 1.0), surface=True)
    wood = res["per_class"]["Healthy wood"]
    assert wood["hd95"] == 0.0 and wood["assd"] == 0.0
