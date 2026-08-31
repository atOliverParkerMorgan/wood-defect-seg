"""Unified compound loss for wood-defect segmentation.

One clean implementation replacing the thesis' two divergent skeleton-recall variants.
The final training loss is::

    total = base(weighted-CE + soft-Dice, all deep-supervision heads)
            + lambda_skel     * SkeletonRecall(head0)     [on by default]
            + lambda_boundary * BoundaryLoss(head0)       [off by default]
            + lambda_blob     * BlobLoss(head0)           [off by default]

``base`` is nnU-Net's own ``DC_and_CE_loss`` (wrapped for deep supervision); the extra
terms operate only on the full-resolution head (index 0) and are gated to run every
N optimiser steps to keep the CPU-side skeletonisation / distance transforms cheap.

This module depends only on torch / numpy / scipy / scikit-image (not nnU-Net), so the
loss maths is unit-testable without the full training stack.
"""
from __future__ import annotations

import concurrent.futures
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


# ======================================================================================
# Weighted cross-entropy class weights (inverse-frequency, normalised)
# ======================================================================================
def build_ce_class_weights(
    num_classes: int,
    rare_idx: int,
    rare_weight: float,
    coverage_weights: dict,
    freqs: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Full-length (incl. background) CE weight vector, normalised so the
    frequency-weighted mean is 1.0 (keeps the loss scale stable)."""
    w = torch.ones(num_classes, dtype=torch.float32)
    for cls, val in (coverage_weights or {}).items():
        cls = int(cls)
        if 0 < cls < num_classes and cls != rare_idx:
            w[cls] = float(val)
    if 0 <= rare_idx < num_classes:
        w[rare_idx] = float(rare_weight)
    if freqs is not None and len(freqs) == num_classes:
        f = torch.tensor(list(freqs), dtype=torch.float32)
        fw_mean = float((w * f).sum())
        if fw_mean > 0:
            w = w / fw_mean
    return w


def _to_index_target(targets: torch.Tensor) -> torch.Tensor:
    tgt = targets.long()
    if tgt.dim() > 1 and tgt.shape[1] == 1:
        tgt = tgt.squeeze(1)
    return tgt


def _onehot_like(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    tgt = _to_index_target(targets)
    onehot = torch.zeros_like(probs)
    onehot.scatter_(1, tgt.unsqueeze(1), 1.0)
    return onehot


# ======================================================================================
# Skeleton recall loss (efficient: downsampled + threaded skeletonisation)
# ======================================================================================
class SkeletonRecallLoss(nn.Module):
    """1 - mean skeleton recall over foreground classes (Kirchhoff et al., ECCV 2024)."""

    def __init__(self, include_background: bool = False, epsilon: float = 1e-5,
                 downsample_factor: int = 2, max_workers: int = 4):
        super().__init__()
        self.include_background = include_background
        self.epsilon = epsilon
        self.downsample_factor = downsample_factor
        self.max_workers = max_workers

    @staticmethod
    def _skeletonize_one(mask: np.ndarray, factor: int) -> np.ndarray:
        from skimage.morphology import skeletonize
        from scipy.ndimage import zoom as nd_zoom

        if not mask.any():
            return np.zeros_like(mask, dtype=np.float32)
        if factor > 1:
            small = nd_zoom(mask.astype(np.float32), 1.0 / factor, order=0).astype(bool)
            skel_small = skeletonize(small).astype(np.float32)
            out = nd_zoom(skel_small, factor, order=0)
            sl = tuple(slice(0, s) for s in mask.shape)
            out = out[sl]
            if out.shape != mask.shape:
                padded = np.zeros(mask.shape, dtype=np.float32)
                ins = tuple(slice(0, min(o, m)) for o, m in zip(out.shape, mask.shape))
                padded[ins] = out[ins]
                out = padded
            return out
        return skeletonize(mask).astype(np.float32)

    @torch.no_grad()
    def _compute_skeleton(self, onehot: torch.Tensor) -> torch.Tensor:
        b, c = onehot.shape[:2]
        arr = onehot.detach().cpu().numpy().astype(bool)
        out = np.zeros_like(arr, dtype=np.float32)
        jobs = [(i, j) for i in range(b) for j in range(c)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self._skeletonize_one, arr[i, j], self.downsample_factor): (i, j)
                       for i, j in jobs}
            for fut in concurrent.futures.as_completed(futures):
                i, j = futures[fut]
                out[i, j] = fut.result()
        return torch.from_numpy(out).to(onehot.device)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        onehot = _onehot_like(probs, targets)
        start = 0 if self.include_background else 1
        probs_fg, onehot_fg = probs[:, start:], onehot[:, start:]
        skel = self._compute_skeleton(onehot_fg)
        spatial = list(range(2, skel.ndim))
        numer = (probs_fg * skel).sum(dim=spatial)
        denom = skel.sum(dim=spatial) + self.epsilon
        return 1.0 - (numer / denom).mean()


# ======================================================================================
# Boundary loss (Kervadec et al., MedIA 2021) — physically-spaced distance transform
# ======================================================================================
class BoundaryLoss(nn.Module):
    """Integral of softmax against the signed distance map of the GT boundary.

    Uses the resampled *plan* spacing so the anisotropic (0.406 vs 0.766 mm) axes are
    weighted physically rather than in voxel units.

    The exact EDT is run at ``1/downsample_factor`` resolution (distances are smooth,
    so a linear-interpolated upsample back to full res is a good approximation — unlike
    a skeleton mask, which needs nearest-neighbour) and the per-(batch, channel) jobs are
    threaded, since ``scipy.ndimage`` releases the GIL. Same recipe as
    :class:`SkeletonRecallLoss`; without it this was ~20x slower than the rest of the
    loss and dominated the whole training step.
    """

    def __init__(self, spacing: Optional[Sequence[float]] = None,
                 include_background: bool = False, classes: Optional[Sequence[int]] = None,
                 downsample_factor: int = 2, max_workers: int = 4):
        super().__init__()
        self.spacing = tuple(spacing) if spacing is not None else None
        self.include_background = include_background
        self.classes = list(classes) if classes is not None else None
        self.downsample_factor = downsample_factor
        self.max_workers = max_workers

    @staticmethod
    def _signed_distance_one(pos: np.ndarray, sampling: Optional[Sequence[float]],
                              factor: int) -> np.ndarray:
        from scipy.ndimage import distance_transform_edt as edt
        from scipy.ndimage import zoom as nd_zoom

        if not pos.any():
            return np.zeros(pos.shape, dtype=np.float32)

        def _dist(mask: np.ndarray, samp: Optional[Sequence[float]]) -> np.ndarray:
            if mask.all():
                return -edt(mask, sampling=samp)
            return edt(~mask, sampling=samp) - edt(mask, sampling=samp)

        if factor <= 1:
            return _dist(pos, sampling).astype(np.float32)

        small = nd_zoom(pos.astype(np.float32), 1.0 / factor, order=0).astype(bool)
        small_sampling = [s * factor for s in sampling] if sampling else None
        small_out = _dist(small, small_sampling) if small.any() else np.zeros_like(small, dtype=np.float32)
        out = nd_zoom(small_out, factor, order=1)
        sl = tuple(slice(0, s) for s in pos.shape)
        out = out[sl]
        if out.shape != pos.shape:
            padded = np.zeros(pos.shape, dtype=np.float32)
            ins = tuple(slice(0, min(o, m)) for o, m in zip(out.shape, pos.shape))
            padded[ins] = out[ins]
            out = padded
        return out.astype(np.float32)

    @torch.no_grad()
    def _signed_distance(self, onehot: torch.Tensor) -> torch.Tensor:
        b, c = onehot.shape[:2]
        spatial_ndim = onehot.ndim - 2
        sampling = self.spacing if (self.spacing and len(self.spacing) == spatial_ndim) else None
        arr = onehot.detach().cpu().numpy().astype(bool)
        out = np.zeros_like(arr, dtype=np.float32)
        jobs = [(i, j) for i in range(b) for j in range(c)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {
                ex.submit(self._signed_distance_one, arr[i, j], sampling, self.downsample_factor): (i, j)
                for i, j in jobs
            }
            for fut in concurrent.futures.as_completed(futures):
                i, j = futures[fut]
                out[i, j] = fut.result()
        return torch.from_numpy(out).to(onehot.device)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        onehot = _onehot_like(probs, targets)
        start = 0 if self.include_background else 1
        idx = self.classes if self.classes is not None else list(range(start, probs.shape[1]))
        idx = [k for k in idx if 0 <= k < probs.shape[1]]
        if not idx:
            return logits.sum() * 0.0
        probs_sel = probs[:, idx]
        onehot_sel = onehot[:, idx]
        dist = self._signed_distance(onehot_sel)
        return (probs_sel * dist).mean()


# ======================================================================================
# Blob loss (Kofler et al., IPMI 2023) — per-connected-component (instance) Dice
# ======================================================================================
class BlobLoss(nn.Module):
    """Average per-instance Dice over connected components of the given classes,
    so many tiny insect-damage instances are not swamped by one large rot region.

    Following Kofler et al., an instance is scored against the prediction with the OTHER
    instances of the same class masked out, so a component is never penalised for
    probability mass that belongs to one of its siblings. Concretely, instance $j$'s
    predicted volume is the mass outside every component of the class, plus its own.

    Getting that denominator wrong is not a subtle matter of calibration. Using the whole
    patch's predicted mass for every instance (which is what this class did until the
    denominator was corrected) makes a perfect prediction score ``(N-1)/(N+1)`` instead of
    0 -- 0.99 at two hundred components -- and past roughly ``2*size/smooth`` components an
    EMPTY prediction scores better than a perfect one, at which point the gradient inside a
    true instance changes sign and erases it. ``smooth`` is 1e-5 to match the Dice term
    nnU-Net builds alongside this one; at the old value of 1.0 that crossover sat at a few
    dozen small components, which this dataset reaches routinely.

    All components of a (case, class) are scored in ONE pass: the component-id map is
    moved to the GPU once and per-component intersections/sizes come from ``index_add_``
    / ``bincount``. The obvious per-component Python loop (one GPU transfer per blob)
    stalls training outright — insect damage alone can have hundreds of components per
    patch, which made epochs slower than the 48h walltime could absorb.
    """

    def __init__(self, classes: Sequence[int], smooth: float = 1e-5):
        super().__init__()
        self.classes = list(classes)
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        from scipy.ndimage import label as cc_label

        probs = torch.softmax(logits, dim=1)
        tgt = _to_index_target(targets)
        total = logits.sum() * 0.0
        count = 0
        b = probs.shape[0]
        for cls in self.classes:
            if cls >= probs.shape[1]:
                continue
            for i in range(b):
                mask_np = (tgt[i] == cls).detach().cpu().numpy()
                if not mask_np.any():
                    continue
                labeled, n = cc_label(mask_np)
                if n == 0:
                    continue
                p = probs[i, cls].reshape(-1)
                comp = torch.from_numpy(labeled.astype(np.int64)).to(p.device).reshape(-1)
                inter = torch.zeros(n + 1, dtype=p.dtype, device=p.device).index_add_(0, comp, p)
                sizes = torch.bincount(comp, minlength=n + 1).to(p.dtype)
                # Mass predicted outside every component of this class. Adding instance
                # j's own intersection back gives exactly "the prediction with the other
                # instances masked out", which is the volume term blob loss calls for.
                outside = p.sum() - inter[1:].sum()
                denom = outside + inter[1:] + sizes[1:]
                dice = 1.0 - (2.0 * inter[1:] + self.smooth) / (denom + self.smooth)
                total = total + dice.sum()
                count += n
        if count == 0:
            return logits.sum() * 0.0
        return total / count


# ======================================================================================
# Focal Tversky loss (Abraham & Khan, ISBI 2019) — recall-biased for rare classes
# ======================================================================================
class FocalTverskyLoss(nn.Module):
    """(1 - Tversky index)^gamma over the selected classes.

    ``beta > alpha`` penalises false negatives harder than false positives — for rot /
    insect damage a missed voxel costs far more (the human corrector must find it from
    scratch) than a spurious one (a quick erase in Slicer). Pure tensor ops, so unlike
    the skeleton/boundary/blob terms it is cheap enough to run every step.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75,
                 classes: Optional[Sequence[int]] = None, include_background: bool = False,
                 smooth: float = 1e-5, eps: float = 1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.classes = list(classes) if classes is not None else None
        self.include_background = include_background
        self.smooth = smooth
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        onehot = _onehot_like(probs, targets)
        start = 0 if self.include_background else 1
        idx = self.classes if self.classes is not None else list(range(start, probs.shape[1]))
        idx = [k for k in idx if 0 <= k < probs.shape[1]]
        if not idx:
            return logits.sum() * 0.0
        p, g = probs[:, idx], onehot[:, idx]
        spatial = list(range(2, p.ndim))
        tp = (p * g).sum(dim=spatial)
        fp = (p * (1.0 - g)).sum(dim=spatial)
        fn = ((1.0 - p) * g).sum(dim=spatial)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        # Two guards, both needed. d/dx x^gamma = gamma*x^(gamma-1) is unbounded at 0 for
        # gamma < 1, and (1 - TI) reaches 0 in two ways. A class absent from the patch has
        # tp = fn = 0, so TI = smooth/smooth = 1 exactly, and the gradient blows up on
        # precisely the patches the network already gets right. At 0.007% prevalence that is
        # most patches, which is what killed e09_focal_tversky: healthy to epoch 39, collapsed
        # at 40, nan from 141, final Dice 0.0. So score only the (sample, class) pairs that
        # contain the class, and keep the base off zero for the ones that are fitted perfectly.
        present = g.sum(dim=spatial) > 0
        if not bool(present.any()):
            return logits.sum() * 0.0
        return ((1.0 - tversky).clamp_min(self.eps) ** self.gamma)[present].mean()


# ======================================================================================
# Compound wrapper (deep-supervision aware)
# ======================================================================================
class WoodCompoundLoss(nn.Module):
    """Add skeleton / boundary / blob terms to a base (DS-wrapped) nnU-Net loss."""

    def __init__(
        self,
        base_loss: nn.Module,
        *,
        skel: Optional[nn.Module] = None,
        lambda_skel: float = 0.0,
        skel_every_n: int = 4,
        boundary: Optional[nn.Module] = None,
        lambda_boundary: float = 0.0,
        boundary_every_n: int = 2,
        boundary_warmup_epochs: int = 0,
        blob: Optional[nn.Module] = None,
        lambda_blob: float = 0.0,
        blob_every_n: int = 2,
        tversky: Optional[nn.Module] = None,
        lambda_tversky: float = 0.0,
        tversky_every_n: int = 1,
        epoch_ref: Optional[Callable[[], int]] = None,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.skel, self.lambda_skel, self.skel_every_n = skel, lambda_skel, max(1, skel_every_n)
        self.boundary, self.lambda_boundary = boundary, lambda_boundary
        self.boundary_every_n = max(1, boundary_every_n)
        self.boundary_warmup_epochs = max(0, boundary_warmup_epochs)
        self.blob, self.lambda_blob, self.blob_every_n = blob, lambda_blob, max(1, blob_every_n)
        self.tversky, self.lambda_tversky = tversky, lambda_tversky
        self.tversky_every_n = max(1, tversky_every_n)
        self.epoch_ref = epoch_ref
        self._step = 0

    def _boundary_factor(self) -> float:
        if self.boundary_warmup_epochs <= 0 or self.epoch_ref is None:
            return 1.0
        try:
            epoch = int(self.epoch_ref())
        except Exception:
            return 1.0
        return min(1.0, epoch / float(self.boundary_warmup_epochs))

    @staticmethod
    def _primary(x):
        return x[0] if isinstance(x, (list, tuple)) else x

    def forward(self, net_output, target):
        loss = self.base_loss(net_output, target)
        self._step += 1
        out0, tgt0 = self._primary(net_output), self._primary(target)

        if self.skel is not None and self.lambda_skel > 0 and self._step % self.skel_every_n == 0:
            loss = loss + self.lambda_skel * self.skel(out0, tgt0)

        if self.boundary is not None and self.lambda_boundary > 0 and self._step % self.boundary_every_n == 0:
            w = self.lambda_boundary * self._boundary_factor()
            if w > 0:
                loss = loss + w * self.boundary(out0, tgt0)

        if self.blob is not None and self.lambda_blob > 0 and self._step % self.blob_every_n == 0:
            loss = loss + self.lambda_blob * self.blob(out0, tgt0)

        if self.tversky is not None and self.lambda_tversky > 0 and self._step % self.tversky_every_n == 0:
            loss = loss + self.lambda_tversky * self.tversky(out0, tgt0)

        return loss


def build_extra_terms(loss_settings, spacing=None, epoch_ref=None) -> dict:
    """Instantiate the optional loss terms from a ``LossSettings`` object.

    Returns kwargs ready to splat into :class:`WoodCompoundLoss`.
    """
    kwargs: dict = {"epoch_ref": epoch_ref}
    if loss_settings.skel_enabled and loss_settings.lambda_skel > 0:
        kwargs["skel"] = SkeletonRecallLoss(
            downsample_factor=loss_settings.skel_downsample,
        )
        kwargs["lambda_skel"] = loss_settings.lambda_skel
        kwargs["skel_every_n"] = loss_settings.skel_every_n
    if loss_settings.boundary_enabled and loss_settings.lambda_boundary > 0:
        kwargs["boundary"] = BoundaryLoss(
            spacing=spacing, downsample_factor=loss_settings.boundary_downsample,
        )
        kwargs["lambda_boundary"] = loss_settings.lambda_boundary
        kwargs["boundary_every_n"] = loss_settings.boundary_every_n
        kwargs["boundary_warmup_epochs"] = loss_settings.boundary_warmup_epochs
    if loss_settings.blob_enabled and loss_settings.lambda_blob > 0:
        kwargs["blob"] = BlobLoss(classes=loss_settings.blob_classes)
        kwargs["lambda_blob"] = loss_settings.lambda_blob
        kwargs["blob_every_n"] = loss_settings.blob_every_n
    if loss_settings.tversky_enabled and loss_settings.lambda_tversky > 0:
        kwargs["tversky"] = FocalTverskyLoss(
            alpha=loss_settings.tversky_alpha,
            beta=loss_settings.tversky_beta,
            gamma=loss_settings.tversky_gamma,
            classes=loss_settings.tversky_classes,
        )
        kwargs["lambda_tversky"] = loss_settings.lambda_tversky
        kwargs["tversky_every_n"] = loss_settings.tversky_every_n
    return kwargs
