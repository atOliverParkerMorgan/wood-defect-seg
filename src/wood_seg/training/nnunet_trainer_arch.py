"""The wood-defect trainer with another network: the same loss, sampling and augmentation as
``nnUNetTrainerWoodDefect`` (so a comparison measures the architecture), the network, optimiser and learning-rate
schedule of nnU-Net's Primus trainers (Wald et al., "Primus: Enforcing attention usage for 3D medical image
segmentation", 2025; shipped with nnunetv2 >= 2.6).

Selected per experiment by ``architecture:`` in training.yaml (`register_experiment` makes the alias inherit the
matching class). Primus has no deep supervision; ``WoodCompoundLoss`` takes the single output as it is. The plans'
patch size must be divisible by 8 (ResEnc-L plans of Dataset011/012: 224 x 128 x 224).

Copied into nnU-Net's ``variants`` folder by ``register_trainer`` next to ``nnUNetTrainerWoodDefect.py``.
"""
from __future__ import annotations

from nnunetv2.training.nnUNetTrainer.primus.primus_trainers import nnUNet_Primus_M_Trainer, nnUNet_PrimusV2M_Trainer
from nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainerWoodDefect import nnUNetTrainerWoodDefect


class nnUNetTrainerWoodDefectPrimusM(nnUNetTrainerWoodDefect, nnUNet_Primus_M_Trainer):
    """Primus-M (8x8x8 tokens, 864 wide, 16 layers) with the wood recipe."""


class nnUNetTrainerWoodDefectPrimusV2M(nnUNetTrainerWoodDefect, nnUNet_PrimusV2M_Trainer):
    """PrimusV2-M (iterative patch embedding; on par with ResEnc-L in the Primus paper) with the wood recipe."""


ARCHITECTURES = {"primus_m": "nnUNetTrainerWoodDefectPrimusM", "primus_v2m": "nnUNetTrainerWoodDefectPrimusV2M"}
