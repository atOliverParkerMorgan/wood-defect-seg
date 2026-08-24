"""nnUNetTrainerWoodDefect — the single, config-driven trainer.

Collapses the thesis' four overlapping trainer variants into one. From ``configs/*.yaml``
it wires:

* the unified compound loss (weighted CE + soft Dice + skeleton recall, and optionally
  boundary / blob) on top of nnU-Net's ``DC_and_CE_loss``;
* extreme-imbalance handling (foreground oversampling 0.67, rare-case duplication, and
  patch centring on the rare label);
* opt-in wood augmentation (longitudinal-mirror removal + synthetic rare-class blobs).

Installed into nnU-Net via ``wood_seg.training.register`` (a copy lands in nnU-Net's
``variants/`` so ``recursive_find_python_class`` can discover it for ``-tr``).
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import torch

from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from wood_seg import config
from wood_seg.config import load_settings
from wood_seg.training.augmentation import (
    RareBlobBank,
    filter_mirror_axes,
    insert_synthetic_transforms,
)
from wood_seg.training.losses import (
    WoodCompoundLoss,
    build_ce_class_weights,
    build_extra_terms,
)


class _RareClassFocusedDataset:
    """Proxy dataset that centres boost-patches on the rare label."""

    def __init__(self, dataset, rare_label_idx: int) -> None:
        self._dataset = dataset
        self.rare_label_idx = rare_label_idx
        self.identifiers = list(dataset.identifiers)

    def load_case(self, identifier: str):
        is_boost = "__rare_boost_" in str(identifier)
        base_id = identifier.split("__rare_boost_")[0] if is_boost else identifier
        data, seg, seg_prev, props = self._dataset.load_case(base_id)
        if is_boost:
            locs = props.get("class_locations", {})
            if self.rare_label_idx in locs and len(locs[self.rare_label_idx]) > 0:
                props = dict(props)
                props["class_locations"] = {self.rare_label_idx: locs[self.rare_label_idx]}
        return data, seg, seg_prev, props

    def __getitem__(self, identifier):
        return self.load_case(identifier)

    def __getattr__(self, name):
        # Resolve _dataset without going through __getattr__ again. Plain
        # ``getattr(self._dataset, name)`` recurses forever whenever _dataset is not yet in
        # __dict__ — which happens when the object is unpickled, so it bites on any platform
        # whose dataloader workers use spawn rather than fork.
        try:
            dataset = object.__getattribute__(self, "_dataset")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(dataset, name)


class nnUNetTrainerWoodDefect(nnUNetTrainer):
    """Config-driven trainer for wood-defect CT segmentation."""

    # Sensible class-attribute defaults; overwritten from config in __init__.
    oversample_foreground_percent: float = 0.67

    # NB: nnUNetTrainer.__init__ introspects the subclass signature and resolves each
    # parameter name via locals(), so this must mirror the parent's explicit parameters
    # (a bare *args/**kwargs raises KeyError: 'args').
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")) -> None:
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._wood = load_settings()
        self._wood_bank = None
        self.oversample_foreground_percent = self._wood.train.oversample_foreground_percent
        self.rare_label_idx = self._wood.train.rare_label_idx
        self.case_oversample_factor = self._wood.train.case_oversample_factor
        if self._wood.train.num_epochs:
            self.num_epochs = self._wood.train.num_epochs

    # ---------------------------------------------------------------- loss
    def _build_loss(self):
        loss = super()._build_loss()
        ls = self._wood.loss

        dc_ce = getattr(loss, "loss", loss)  # unwrap DeepSupervisionWrapper if present
        if hasattr(dc_ce, "weight_ce"):
            dc_ce.weight_ce = ls.lambda_ce
        if hasattr(dc_ce, "weight_dice"):
            dc_ce.weight_dice = ls.lambda_dice

        if ls.weighted_ce and hasattr(dc_ce, "ce"):
            n = self.label_manager.num_segmentation_heads
            freqs = config.CLASS_FREQS if len(config.CLASS_FREQS) == n else None
            weights = build_ce_class_weights(
                n, self.rare_label_idx, ls.rare_class_weight, ls.coverage_weights, freqs
            ).to(self.device)
            ignore_idx = getattr(dc_ce.ce, "ignore_index", -100)
            dc_ce.ce = RobustCrossEntropyLoss(weight=weights, ignore_index=ignore_idx)
            self.print_to_log_file(f"WoodDefect: weighted CE = {weights.tolist()}")

        spacing = None
        try:
            spacing = tuple(self.configuration_manager.spacing)
        except Exception:
            pass
        extra = build_extra_terms(ls, spacing=spacing, epoch_ref=lambda: getattr(self, "current_epoch", 0))
        active = [k for k in ("skel", "boundary", "blob", "tversky") if extra.get(k) is not None]
        self.print_to_log_file(f"WoodDefect: extra loss terms active = {active or 'none'}")
        return WoodCompoundLoss(loss, **extra)

    # ---------------------------------------------------------------- imbalance
    def get_tr_and_val_datasets(self):
        dataset_tr, dataset_val = super().get_tr_and_val_datasets()
        self.dataset_tr = dataset_tr
        self._duplicate_rare_class_cases()
        if getattr(self, "dataset_tr", None) is not None:
            self.dataset_tr = _RareClassFocusedDataset(self.dataset_tr, self.rare_label_idx)
        return self.dataset_tr, dataset_val

    def _load_case_properties(self, identifier: str):
        if not hasattr(self.dataset_tr, "source_folder"):
            return None
        pkl_path = os.path.join(self.dataset_tr.source_folder, identifier + ".pkl")
        if not os.path.exists(pkl_path):
            return None
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    def _duplicate_rare_class_cases(self) -> None:
        if getattr(self, "dataset_tr", None) is None:
            return
        rare_ids = []
        for identifier in list(self.dataset_tr.identifiers):
            try:
                props = self._load_case_properties(identifier)
                if props is None:
                    continue
                locs = props.get("class_locations", {})
                if self.rare_label_idx in locs and len(locs[self.rare_label_idx]) > 0:
                    rare_ids.append(identifier)
            except Exception as exc:
                self.print_to_log_file(f"WoodDefect: could not read {identifier}: {exc}")

        if not rare_ids:
            self.print_to_log_file(
                f"WoodDefect: no training cases contain label {self.rare_label_idx} "
                "— relying on loss weight + oversample percent only."
            )
            return

        n_added = 0
        for identifier in rare_ids:
            for i in range(self.case_oversample_factor):
                self.dataset_tr.identifiers.append(f"{identifier}__rare_boost_{i}")
                n_added += 1
        self.print_to_log_file(
            f"WoodDefect: {len(rare_ids)} rare-class case(s) -> +{n_added} boost copies "
            f"(total {len(self.dataset_tr.identifiers)})."
        )

    # ---------------------------------------------------------------- augmentation
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rot, dummy, initial, mirror = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if self._wood.train.aug.disable_longitudinal_mirror:
            new_mirror = filter_mirror_axes(mirror, self._wood.train.aug.longitudinal_axis)
            self.print_to_log_file(f"WoodDefect: mirror axes {mirror} -> {new_mirror}")
            mirror = new_mirror
        return rot, dummy, initial, mirror

    def get_training_transforms(self, *args, **kwargs):
        # super() proxies the base whether it is a static or instance method (version-safe).
        transforms = super().get_training_transforms(*args, **kwargs)
        aug = self._wood.train.aug
        if not (aug.copy_paste_enabled or aug.procedural_crack_enabled):
            return transforms
        try:
            if aug.copy_paste_enabled and self._wood_bank is None:
                self._wood_bank = self._build_blob_bank()
            transforms = insert_synthetic_transforms(transforms, self._wood_bank, aug)
            self.print_to_log_file("WoodDefect: synthetic rare-class augmentation enabled.")
        except Exception as exc:  # never let augmentation break training
            self.print_to_log_file(f"WoodDefect: synthetic augmentation skipped ({exc}).")
        return transforms

    def _training_case_ids(self):
        """The case ids this fold trains on, from ``splits_final.json``.

        The blob bank must not see the validation cases, so this is a hard requirement
        rather than a refinement — see :meth:`RareBlobBank.build`. Returns ``None`` when the
        split cannot be read, and the caller then disables copy-paste instead of falling
        back to every case.
        """
        pre = os.environ.get("nnUNet_preprocessed")
        if not pre:
            return None
        splits_path = Path(pre) / self.plans_manager.dataset_name / "splits_final.json"
        if not splits_path.is_file():
            return None
        try:
            import json

            with open(splits_path, encoding="utf-8") as f:
                splits = json.load(f)
            fold = int(self.fold)
        except Exception:
            return None
        if not isinstance(splits, list) or not (0 <= fold < len(splits)):
            return None
        train = splits[fold].get("train")
        return list(train) if train else None

    def _build_blob_bank(self):
        raw = os.environ.get("nnUNet_raw")
        if not raw:
            return None
        ds_dir = Path(raw) / self.plans_manager.dataset_name
        images_dir, labels_dir = ds_dir / "imagesTr", ds_dir / "labelsTr"
        if not labels_dir.is_dir():
            return None

        case_ids = self._training_case_ids()
        if case_ids is None:
            # Refuse rather than harvest from every case: a bank built over labelsTr pastes
            # instances taken from this fold's validation cases into its training patches.
            raise RuntimeError(
                "cannot determine this fold's training cases from splits_final.json, so the "
                "rare-blob bank would leak the validation fold — copy-paste stays off"
            )

        classes = [c for c in self._wood.loss.blob_classes] or [3, 5, 6]
        bank = RareBlobBank.build(images_dir, labels_dir, classes, case_ids=case_ids)
        self.print_to_log_file(
            f"WoodDefect: rare-blob bank built ({len(bank)} instances "
            f"from {len(case_ids)} fold-{self.fold} training case(s))."
        )
        return bank
