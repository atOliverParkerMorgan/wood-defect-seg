import torch
import torch.nn as nn

from wood_seg.training.losses import (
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
    ls = LossSettings()  # skel on, boundary/blob off
    extra = build_extra_terms(ls)
    assert "skel" in extra
    assert extra.get("boundary") is None
    assert extra.get("blob") is None

    ls.boundary_enabled = True
    ls.blob_enabled = True
    extra = build_extra_terms(ls, spacing=(0.406, 0.406, 0.766))
    assert extra.get("boundary") is not None
    assert extra.get("blob") is not None
