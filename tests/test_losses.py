import numpy as np
import torch
import torch.nn as nn

from wood_seg.training.losses import (
    BlobLoss,
    FocalTverskyLoss,
    SkeletonRecallLoss,
    WoodCompoundLoss,
    build_ce_class_weights,
    build_extra_terms,
)
from wood_seg.config import LossSettings


def test_ce_weights_shape_and_rare_emphasis():
    w = build_ce_class_weights(7, 6, 10.0, {1: 1.5, 2: 5.5, 3: 10.0, 4: 3.0, 5: 7.0}, None)
    assert w.shape[0] == 7
    assert torch.isfinite(w).all()
    assert float(w[6]) > float(w[1])  # rare class heavier than healthy wood


def test_skeleton_recall_scalar_in_unit_range():
    logits = torch.randn(1, 7, 16, 16, 16)
    target = torch.zeros(1, 1, 16, 16, 16, dtype=torch.long)
    target[0, 0, 4:12, 8, 8] = 5  # a thin line -> non-empty skeleton
    loss = SkeletonRecallLoss(downsample_factor=1)(logits, target)
    assert loss.dim() == 0
    assert 0.0 <= float(loss) <= 1.0


class _ZeroBase(nn.Module):
    def forward(self, net_output, target):
        out0 = net_output[0] if isinstance(net_output, (list, tuple)) else net_output
        return out0.float().sum() * 0.0


def test_compound_adds_skeleton_term():
    logits = torch.randn(1, 7, 16, 16, 16)
    target = torch.zeros(1, 1, 16, 16, 16, dtype=torch.long)
    target[0, 0, 4:12, 8, 8] = 5
    compound = WoodCompoundLoss(
        _ZeroBase(), skel=SkeletonRecallLoss(downsample_factor=1),
        lambda_skel=1.0, skel_every_n=1,
    )
    loss = compound(logits, target)
    assert loss.dim() == 0
    assert float(loss) > 0.0  # base is 0, so the whole loss is the skeleton term


def test_build_extra_terms_respects_toggles():
    ls = LossSettings()  # skel on, boundary/blob/tversky off
    extra = build_extra_terms(ls)
    assert "skel" in extra
    assert extra.get("boundary") is None
    assert extra.get("blob") is None
    assert extra.get("tversky") is None

    ls.boundary_enabled = True
    ls.blob_enabled = True
    ls.tversky_enabled = True
    extra = build_extra_terms(ls, spacing=(0.406, 0.406, 0.766))
    assert extra.get("boundary") is not None
    assert extra.get("blob") is not None
    assert extra.get("tversky") is not None


def _blob_loss_reference(probs, tgt, classes, smooth):
    """The original (slow) per-component loop — ground truth for the vectorised version."""
    from scipy.ndimage import label as cc_label

    total, count = 0.0, 0
    for cls in classes:
        for i in range(probs.shape[0]):
            mask_np = (tgt[i] == cls).numpy()
            if not mask_np.any():
                continue
            labeled, n = cc_label(mask_np)
            p = probs[i, cls]
            for comp in range(1, n + 1):
                comp_mask = torch.from_numpy((labeled == comp).astype(np.float32))
                inter = (p * comp_mask).sum()
                denom = p.sum() + comp_mask.sum()
                total += float(1.0 - (2.0 * inter + smooth) / (denom + smooth))
                count += 1
    return total / count


def test_blob_loss_vectorised_matches_reference():
    torch.manual_seed(0)
    logits = torch.randn(2, 7, 12, 12, 12)
    target = torch.zeros(2, 1, 12, 12, 12, dtype=torch.long)
    # several disconnected instances across two rare classes
    target[0, 0, 1:3, 1:3, 1:3] = 3
    target[0, 0, 8:10, 8:10, 8:10] = 3
    target[0, 0, 5, 5, 5] = 6
    target[1, 0, 2:4, 6:8, 2:4] = 6
    loss = BlobLoss(classes=[3, 5, 6])(logits, target)
    probs = torch.softmax(logits, dim=1)
    ref = _blob_loss_reference(probs, target.squeeze(1), [3, 5, 6], smooth=1.0)
    assert abs(float(loss) - ref) < 1e-4


def test_blob_loss_no_instances_is_zero():
    logits = torch.randn(1, 7, 8, 8, 8)
    target = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)  # background only
    loss = BlobLoss(classes=[3, 5, 6])(logits, target)
    assert float(loss) == 0.0


def test_focal_tversky_perfect_prediction_near_zero():
    target = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    target[0, 0, 2:6, 2:6, 2:6] = 3
    logits = torch.full((1, 7, 8, 8, 8), -20.0)
    logits.scatter_(1, target.expand(1, 1, 8, 8, 8), 20.0)  # ~one-hot on the target
    loss = FocalTverskyLoss(classes=[3])(logits, target)
    assert float(loss) < 1e-3


def test_focal_tversky_recall_bias():
    """With beta > alpha, false negatives must cost more than false positives."""
    target = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    target[0, 0, 2:6, 2:6, 2:6] = 3

    # under-segmentation: predict background everywhere (all FNs on class 3)
    logits_fn = torch.full((1, 7, 8, 8, 8), -20.0)
    logits_fn[:, 0] = 20.0
    # over-segmentation: predict class 3 everywhere (all FPs outside the cube)
    logits_fp = torch.full((1, 7, 8, 8, 8), -20.0)
    logits_fp[:, 3] = 20.0

    ft = FocalTverskyLoss(alpha=0.3, beta=0.7, classes=[3])
    assert float(ft(logits_fn, target)) > float(ft(logits_fp, target))


def test_focal_tversky_absent_class_is_ignored():
    """A class with no ground-truth voxels in the patch must not contribute.

    Without this, tp = fn = 0 makes the Tversky index exactly 1, so the term becomes
    0**gamma and its derivative diverges. That is what collapsed e09_focal_tversky: at
    0.007 % prevalence almost every patch is empty of insect damage.
    """
    target = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    target[0, 0, 2:6, 2:6, 2:6] = 3  # class 6 appears nowhere
    logits = torch.full((1, 7, 8, 8, 8), -20.0)
    logits.scatter_(1, target.expand(1, 1, 8, 8, 8), 20.0)

    only_absent = FocalTverskyLoss(classes=[6])(logits, target)
    assert float(only_absent) == 0.0

    # Adding the absent class alongside a present one must not change the value.
    present = FocalTverskyLoss(classes=[3])(logits, target)
    both = FocalTverskyLoss(classes=[3, 6])(logits, target)
    assert abs(float(both) - float(present)) < 1e-6


def test_focal_tversky_gradient_stays_finite():
    """Confidently predicting an absent class as absent must not poison the gradient.

    This is the exact regime that killed e09_focal_tversky, and it is nasty because the
    LOSS VALUE never shows it. Once the model is confident, false positives underflow, the
    Tversky index reaches 1, and ``(1 - TI) ** 0.75`` evaluates to a perfectly innocent
    0.0 — while its derivative, ``0.75 * 0.0 ** -0.25``, is infinite. The unguarded term
    reports loss 0.0 with a non-finite gradient for every confidence gap at or above 40,
    so training looks healthy while the weights are being corrupted. In the real run that
    surfaced as a collapse at epoch 40 and ``nan`` losses from epoch 141.
    """
    target = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    target[0, 0, 2:6, 2:6, 2:6] = 3  # class 6 appears nowhere

    for gap in (40.0, 120.0):
        for classes in ([6], [3, 5, 6]):
            logits = torch.zeros(1, 7, 8, 8, 8)
            logits[:, 6] = -gap  # confident that insect damage is absent
            logits.requires_grad_(True)
            loss = FocalTverskyLoss(classes=classes)(logits, target)
            loss.backward()
            assert torch.isfinite(loss), f"loss not finite (gap={gap}, classes={classes})"
            assert torch.isfinite(logits.grad).all(), (
                f"gradient not finite (gap={gap}, classes={classes}) — the focal exponent "
                "is diverging on a class the patch does not contain"
            )
