"""Wood-specific augmentation for the nnU-Net trainer.

Two independent pieces, both opt-in via ``configs/training.yaml`` (the proven nnU-Net
result used default augmentation, so nothing here is on by default):

* ``filter_mirror_axes`` — drop the longitudinal (trunk) axis from random mirroring.
* ``CopyPasteRareClass`` / ``ProceduralCrack`` — synthetic rare-class instances, the
  roadmap's flagship idea for the 0.13 % rot / 0.007 % insect classes.

The transforms target ``batchgeneratorsv2`` (nnU-Net v2's augmentation backend). If that
API is unavailable the module still imports (a no-op fallback base is used), so the rest
of the package and the tests are never blocked by an augmentation-API mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:  # nnU-Net v2 augmentation backend
    from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
    _HAS_BGV2 = True
except Exception:  # pragma: no cover - import-safe fallback
    _HAS_BGV2 = False

    class BasicTransform:  # minimal shim so the module imports without batchgeneratorsv2
        def __call__(self, **data_dict):
            return self.apply(data_dict, **self.get_parameters(**data_dict))

        def get_parameters(self, **data_dict) -> dict:
            return {}

        def apply(self, data_dict: dict, **params) -> dict:
            return data_dict


def filter_mirror_axes(mirror_axes, longitudinal_axis: int):
    """Return *mirror_axes* with the longitudinal axis removed (protects growth direction)."""
    if mirror_axes is None:
        return mirror_axes
    return tuple(a for a in mirror_axes if a != longitudinal_axis)


# ======================================================================================
# Rare-class blob bank
# ======================================================================================
@dataclass
class Blob:
    image: np.ndarray  # cropped raw intensities [x, y, z]
    mask: np.ndarray   # bool component mask [x, y, z]
    cls: int


class RareBlobBank:
    """A cache of real rare-class instances extracted from the training labels."""

    def __init__(self, blobs: Optional[List[Blob]] = None):
        self.blobs: List[Blob] = blobs or []

    def __len__(self) -> int:
        return len(self.blobs)

    @classmethod
    def build(
        cls,
        images_dir: Path,
        labels_dir: Path,
        classes: Sequence[int],
        max_per_class: int = 60,
        min_voxels: int = 8,
        case_ids: Optional[Sequence[str]] = None,
    ) -> "RareBlobBank":
        """Harvest rare-class instances from ``labels_dir``.

        ``case_ids`` restricts the harvest to the current fold's training cases and is
        required for a valid run. Without it the bank is drawn from every case in
        ``labelsTr``, including the fold's validation cases, so training patches get real
        instances pasted into them straight out of the data the model is scored on. Under
        leave-one-log-out that is a direct train-on-test leak.
        """
        import nibabel as nib
        from scipy.ndimage import find_objects, label as cc_label

        images_dir, labels_dir = Path(images_dir), Path(labels_dir)
        allowed = {str(c) for c in case_ids} if case_ids is not None else None
        blobs: List[Blob] = []
        per_class = {int(c): 0 for c in classes}

        for label_path in sorted(labels_dir.glob("*.nii.gz")):
            case_id = label_path.name[: -len(".nii.gz")]
            if allowed is not None and case_id not in allowed:
                continue
            img_path = images_dir / f"{case_id}_0000.nii.gz"
            if not img_path.exists():
                continue
            lbl = np.asarray(nib.load(str(label_path)).dataobj)
            img = np.asarray(nib.load(str(img_path)).dataobj)
            for c in classes:
                c = int(c)
                if per_class[c] >= max_per_class:
                    continue
                labeled, n = cc_label(lbl == c)
                if n == 0:
                    continue
                for comp_id, sl in enumerate(find_objects(labeled), start=1):
                    if sl is None:
                        continue
                    # Must compare to this component's id, not `> 0`: a second,
                    # disconnected instance of the same class can have a bounding box
                    # that overlaps this one's (e.g. an L-shaped blob), in which case
                    # `> 0` would pull stray voxels from that other instance into this
                    # blob's mask.
                    comp_mask = labeled[sl] == comp_id
                    if comp_mask.sum() < min_voxels:
                        continue
                    blobs.append(Blob(np.asarray(img[sl], dtype=np.float32),
                                      np.asarray(comp_mask), c))
                    per_class[c] += 1
                    if per_class[c] >= max_per_class:
                        break
        return cls(blobs)


# ======================================================================================
# Copy-paste transform
# ======================================================================================
class CopyPasteRareClass(BasicTransform):
    """Paste real rare-class blobs into healthy-wood regions of the patch.

    Placement is biased toward each class's anatomical host when present in the patch
    (rot near knots, insect near bark — the thesis' spatial priors), else any healthy
    voxel. Intensities are renormalised to the local patch statistics so pastes blend in.
    """

    HOST = {3: 2, 6: 4}  # rot -> knot, insect -> bark

    def __init__(self, bank: RareBlobBank, max_paste: int = 3, healthy_label: int = 1,
                 prob: float = 0.5, rng: Optional[np.random.Generator] = None,
                 soft_carve: bool = False, soft_margin: float = 2.0,
                 preserve_intensity: bool = False, radial: bool = False):
        super().__init__()
        self.bank = bank
        self.max_paste = max_paste
        self.healthy_label = healthy_label
        self.prob = prob
        self.rng = rng or np.random.default_rng()
        self.soft_carve = soft_carve
        self.soft_margin = soft_margin
        self.preserve_intensity = preserve_intensity
        self.radial = radial

    def get_parameters(self, **data_dict) -> dict:
        return {}

    def apply(self, data_dict: dict, **params) -> dict:
        if len(self.bank) == 0 or self.rng.random() > self.prob:
            return data_dict
        image = data_dict.get("image")
        seg = data_dict.get("segmentation")
        if image is None or seg is None:
            return data_dict

        img_np, img_is_torch = _as_numpy(image)
        seg_np, seg_is_torch = _as_numpy(seg)
        img_vol = img_np[0]
        seg_vol = seg_np[0]
        healthy = seg_vol == self.healthy_label
        if not healthy.any():
            return data_dict
        h_mean, h_std = float(img_vol[healthy].mean()), float(img_vol[healthy].std()) + 1e-6

        n = int(self.rng.integers(1, self.max_paste + 1))
        for _ in range(n):
            blob = self.bank.blobs[int(self.rng.integers(0, len(self.bank)))]
            if any(b > s for b, s in zip(blob.mask.shape, img_vol.shape)):
                continue
            corner = self._pick_corner(seg_vol, blob)
            if corner is None:
                continue
            sl = tuple(slice(c, c + d) for c, d in zip(corner, blob.mask.shape))
            m = blob.mask
            b_img = blob.image

            if self.preserve_intensity:
                # The original rescale forced the pasted region's mean onto the healthy-wood
                # mean of the destination patch, which erases the attenuation deficit that
                # *defines* rot and insect damage — the model was being shown a defect-shaped
                # region of ordinary wood. Keep the blob's own contrast against its source
                # wood and re-seat that offset on the destination's healthy level instead.
                src_ctx = b_img[~m]
                src_ref = float(src_ctx.mean()) if src_ctx.size else float(b_img.mean())
                paste_vals = (b_img - src_ref) + h_mean
            else:
                b_norm = (b_img - b_img.mean()) / (b_img.std() + 1e-6)
                paste_vals = b_norm * h_std + h_mean

            if self.soft_carve:
                # A hard mask leaves a step in attenuation at the blob edge. That step is a
                # stronger and more learnable cue than the defect texture itself, so the model
                # can score well by finding seams that do not exist in real logs. Ramp the
                # paste over a few voxels using the distance transform of the mask.
                w = self._carve_weights(m)
                dst = img_vol[sl]
                img_vol[sl] = dst * (1.0 - w) + paste_vals * w
                # Label only the majority-pasted core. A voxel that is 30 % defect and 70 %
                # host wood should not be taught as a confident defect. At the default
                # margin of 2 the outermost mask voxel gets exactly 0.5, so the labelled
                # region equals the mask; a larger margin deliberately shrinks it by a voxel.
                seg_vol[sl][w >= 0.5] = blob.cls
            else:
                img_vol[sl][m] = paste_vals[m]
                seg_vol[sl][m] = blob.cls

        if img_is_torch:
            import torch
            data_dict["image"] = torch.as_tensor(img_np, device=image.device, dtype=image.dtype)
        if seg_is_torch:
            import torch
            data_dict["segmentation"] = torch.as_tensor(seg_np, device=seg.device, dtype=seg.dtype)
        return data_dict

    def _carve_weights(self, mask: np.ndarray) -> np.ndarray:
        """Blend weights that ramp up from the mask edge to 1 in its interior.

        ``distance_transform_edt`` gives the outermost mask voxel a distance of 1, so the
        edge weight is ``1 / soft_margin`` and the ramp reaches 1 at ``soft_margin`` voxels
        deep. The step at the boundary is therefore reduced from 1 to ``1 / soft_margin``
        instead of being removed outright, which is the point: the seam stops being the most
        learnable thing in the patch.
        """
        from scipy.ndimage import distance_transform_edt

        margin = max(1e-6, float(self.soft_margin))
        inner = distance_transform_edt(mask)
        return np.clip(inner / margin, 0.0, 1.0).astype(np.float32)

    def _pick_corner(self, seg_vol: np.ndarray, blob: Blob) -> Optional[Tuple[int, ...]]:
        shape = seg_vol.shape
        dims = blob.mask.shape
        host_cls = self.HOST.get(blob.cls)
        # Prefer a corner where the blob centre lands on healthy wood (near host if present).
        target = None
        if host_cls is not None and (seg_vol == host_cls).any():
            target = seg_vol == host_cls
        elif (seg_vol == self.healthy_label).any():
            target = seg_vol == self.healthy_label
        if target is None:
            return None

        if self.radial:
            # Only the centre voxel was ever constrained, so a blob centred on the thin bark
            # ring got pasted across bark, healthy wood, and the air outside the log, and every
            # one of those voxels was relabelled as the defect. Require the whole footprint to
            # land inside the log instead, and keep the host-class bias as a preference.
            inside = seg_vol != 0
            ok = self._fully_inside(inside, dims)
            if ok is not None and ok.any():
                combined = ok & target
                target = combined if combined.any() else ok

        coords = np.argwhere(target)
        if len(coords) == 0:
            return None
        pick = coords[int(self.rng.integers(0, len(coords)))]
        corner = [int(np.clip(pick[i] - dims[i] // 2, 0, shape[i] - dims[i])) for i in range(len(dims))]

        if self.radial:
            sl = tuple(slice(c, c + d) for c, d in zip(corner, dims))
            # Refuse a placement that would still overlap background.
            if (seg_vol[sl] == 0).any():
                return None
        return tuple(corner)

    @staticmethod
    def _fully_inside(inside: np.ndarray, dims: Tuple[int, ...]) -> Optional[np.ndarray]:
        """Centres for which a ``dims``-sized box stays entirely within ``inside``.

        Uses a minimum filter, which is an erosion by the box: a centre survives only if
        every voxel of the footprint around it is inside the log.
        """
        try:
            from scipy.ndimage import minimum_filter
        except Exception:  # pragma: no cover
            return None
        size = tuple(max(1, int(d)) for d in dims)
        return minimum_filter(inside.astype(np.uint8), size=size, mode="constant", cval=0) > 0


# ======================================================================================
# Procedural crack transform
# ======================================================================================
class ProceduralCrack(BasicTransform):
    """Insert a thin radial ring-break plane from the pith outward (geometry-defined crack)."""

    def __init__(self, crack_label: int = 5, prob: float = 0.3, intensity_drop: float = 1.5,
                 thickness: int = 1, rng: Optional[np.random.Generator] = None):
        super().__init__()
        self.crack_label = crack_label
        self.prob = prob
        self.intensity_drop = intensity_drop
        self.thickness = thickness
        self.rng = rng or np.random.default_rng()

    def get_parameters(self, **data_dict) -> dict:
        return {}

    def apply(self, data_dict: dict, **params) -> dict:
        if self.rng.random() > self.prob:
            return data_dict
        image = data_dict.get("image")
        seg = data_dict.get("segmentation")
        if image is None or seg is None:
            return data_dict

        img_np, img_is_torch = _as_numpy(image)
        seg_np, seg_is_torch = _as_numpy(seg)
        img_vol, seg_vol = img_np[0], seg_np[0]
        wood = seg_vol >= 1
        if not wood.any():
            return data_dict

        # Split axis 2 (last) as the longitudinal axis by convention; draw the plane in axial slices.
        angle = float(self.rng.uniform(0, np.pi))
        dx, dy = np.cos(angle), np.sin(angle)
        nz = img_vol.shape[2]
        wood_lo = float(np.percentile(img_vol[wood], 5))
        drop = self.intensity_drop * (float(img_vol[wood].std()) + 1e-6)
        for z in range(nz):
            sl_wood = wood[:, :, z]
            if not sl_wood.any():
                continue
            ys, xs = np.nonzero(sl_wood)
            cx, cy = xs.mean(), ys.mean()
            for r in range(0, int(max(sl_wood.shape))):
                px = int(round(cy + r * dy))
                py = int(round(cx + r * dx))
                if not (0 <= px < sl_wood.shape[0] and 0 <= py < sl_wood.shape[1]):
                    break
                if not sl_wood[px, py]:
                    continue
                for tx in range(-self.thickness, self.thickness + 1):
                    qx = px + tx
                    if 0 <= qx < sl_wood.shape[0] and seg_vol[qx, py, z] >= 1:
                        seg_vol[qx, py, z] = self.crack_label
                        img_vol[qx, py, z] = min(img_vol[qx, py, z], wood_lo) - drop

        if img_is_torch:
            import torch
            data_dict["image"] = torch.as_tensor(img_np, device=image.device, dtype=image.dtype)
        if seg_is_torch:
            import torch
            data_dict["segmentation"] = torch.as_tensor(seg_np, device=seg.device, dtype=seg.dtype)
        return data_dict


def _as_numpy(x):
    """Return (numpy_array, was_torch). Shares memory for torch CPU tensors."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy(), True
    return np.asarray(x), False


def insert_synthetic_transforms(compose, bank: Optional[RareBlobBank], aug_settings) -> object:
    """Prepend enabled synthetic transforms to an nnU-Net ComposeTransforms."""
    extra = []
    if aug_settings.copy_paste_enabled and bank is not None and len(bank) > 0:
        extra.append(CopyPasteRareClass(
            bank,
            max_paste=aug_settings.copy_paste_max,
            soft_carve=getattr(aug_settings, "copy_paste_soft_carve", False),
            soft_margin=getattr(aug_settings, "copy_paste_soft_margin", 2.0),
            preserve_intensity=getattr(aug_settings, "copy_paste_preserve_intensity", False),
            radial=getattr(aug_settings, "copy_paste_radial", False),
        ))
    if aug_settings.procedural_crack_enabled:
        extra.append(ProceduralCrack())
    if extra and hasattr(compose, "transforms"):
        compose.transforms = extra + list(compose.transforms)
    return compose
