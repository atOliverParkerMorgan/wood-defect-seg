"""Single source of truth: class map, colours, spacing, and loss/training settings.

Values come from ``configs/*.yaml`` when present, otherwise from the built-in
defaults below — so the package is fully functional even before the YAML files are
edited. The trainer (which runs in a separate ``nnUNetv2_train`` process) locates the
configs via the ``WOODSEG_CONFIG_DIR`` env var, falling back to the repo's ``configs/``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import yaml
except Exception:  # pragma: no cover - yaml is a hard dep, but stay import-safe
    yaml = None


# --------------------------------------------------------------------------------------
# Built-in defaults (mirror configs/*.yaml)
# --------------------------------------------------------------------------------------
DATASET_ID = 1
DATASET_NAME = "WoodDefects"

# index -> (english name, RGB). Indices/colours match the thesis dataset.
_CLASS_DEFS = [
    ("Background", (214, 149, 170)),
    ("Healthy wood", (163, 56, 212)),
    ("Knot", (174, 60, 29)),
    ("Rot", (153, 242, 107)),
    ("Bark", (38, 114, 129)),
    ("Crack", (222, 137, 84)),
    ("Insect damage", (63, 19, 205)),
]
_DEFAULT_FREQS = [0.454862, 0.473440, 0.014032, 0.001256, 0.048018, 0.008318, 0.000074]
_DEFAULT_RAW_SPACING = (0.766, 0.766, 0.400)  # in-plane, in-plane, along-log (see dataset.yaml)
_DEFAULT_RARE_IDX = 6


def _find_up(target: str) -> Optional[Path]:
    """Walk upward from this file looking for a directory/file named *target*."""
    for parent in Path(__file__).resolve().parents:
        cand = parent / target
        if cand.exists():
            return cand
    return None


def config_dir() -> Optional[Path]:
    env = os.environ.get("WOODSEG_CONFIG_DIR")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    return _find_up("configs")


def experiments_dir() -> Optional[Path]:
    """The repo's ``experiments/`` directory (one config-override dir per experiment)."""
    return _find_up("experiments")


def _load_yaml(name: str) -> dict:
    """Load *name* from the active config dir, falling back to the repo ``configs/``.

    The fallback lets an experiment dir (``WOODSEG_CONFIG_DIR``) override only the
    files it changes — e.g. just ``loss.yaml`` — and inherit the rest.
    """
    if yaml is None:
        return {}
    dirs = []
    d = config_dir()
    if d is not None:
        dirs.append(d)
    base = _find_up("configs")
    if base is not None and base not in dirs:
        dirs.append(base)
    for directory in dirs:
        path = directory / name
        if not path.is_file():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}
    return {}


# --------------------------------------------------------------------------------------
# Dataset / class map (resolved at import, with fallback)
# --------------------------------------------------------------------------------------
def _resolve_dataset():
    cfg = _load_yaml("dataset.yaml")
    classes = cfg.get("classes")
    if isinstance(classes, dict) and classes:
        items = sorted(((int(k), v) for k, v in classes.items()), key=lambda kv: kv[0])
        names = [v[0] for _, v in items]
        colors = [tuple(v[1]) for _, v in items]
    else:
        names = [n for n, _ in _CLASS_DEFS]
        colors = [c for _, c in _CLASS_DEFS]
    return {
        "dataset_id": int(cfg.get("dataset_id", DATASET_ID)),
        "dataset_name": str(cfg.get("dataset_name", DATASET_NAME)),
        "file_ending": str(cfg.get("file_ending", ".nii.gz")),
        "channel_names": cfg.get("channel_names", {"0": "CT"}),
        "names": names,
        "colors": colors,
        "freqs": list(cfg.get("class_freqs", _DEFAULT_FREQS)),
        "raw_spacing": tuple(cfg.get("raw_spacing", _DEFAULT_RAW_SPACING)),
        "rare_label_idx": int(cfg.get("rare_label_idx", _DEFAULT_RARE_IDX)),
    }


_DS = _resolve_dataset()

DATASET_ID = _DS["dataset_id"]
DATASET_NAME = _DS["dataset_name"]
DATASET_FOLDER = f"Dataset{DATASET_ID:03d}_{DATASET_NAME}"
FILE_ENDING = _DS["file_ending"]
CHANNEL_NAMES = _DS["channel_names"]
CLASS_NAMES = _DS["names"]
CLASS_COLORS = _DS["colors"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_FREQS = _DS["freqs"]
RAW_SPACING = _DS["raw_spacing"]
RARE_LABEL_IDX = _DS["rare_label_idx"]

# nnU-Net v2 label dict: {name: index} with "background": 0 first.
LABELS = {("background" if i == 0 else CLASS_NAMES[i]): i for i in range(NUM_CLASSES)}

# Partially scanned log ends in the unannotated logs. Deliberately not a class: adding it to
# CLASS_NAMES would change the nnU-Net label set and every trainer.
IGNORE_LABEL = 7
IGNORE_NAME = "Ignore (partial scan)"
IGNORE_COLOR = (128, 128, 128)


# --------------------------------------------------------------------------------------
# Loss / training settings (for the trainer)
# --------------------------------------------------------------------------------------
@dataclass
class LossSettings:
    lambda_ce: float = 1.0
    lambda_dice: float = 1.0
    weighted_ce: bool = True
    rare_class_weight: float = 10.0
    coverage_weights: dict = field(default_factory=lambda: {1: 1.5, 2: 5.5, 3: 10.0, 4: 3.0, 5: 7.0})
    skel_enabled: bool = True
    lambda_skel: float = 0.5
    skel_every_n: int = 4
    skel_downsample: int = 2
    boundary_enabled: bool = False
    lambda_boundary: float = 0.5
    boundary_warmup_epochs: int = 50
    boundary_every_n: int = 2
    boundary_downsample: int = 2
    blob_enabled: bool = False
    lambda_blob: float = 0.5
    blob_every_n: int = 2
    blob_classes: list = field(default_factory=lambda: [3, 5, 6])
    tversky_enabled: bool = False
    lambda_tversky: float = 0.5
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    tversky_gamma: float = 0.75
    tversky_every_n: int = 1
    tversky_classes: list = field(default_factory=lambda: [3, 5, 6])


@dataclass
class AugSettings:
    disable_longitudinal_mirror: bool = False
    longitudinal_axis: int = 1
    copy_paste_enabled: bool = False
    copy_paste_max: int = 3
    # Soft carving, intensity preservation and radial placement. All default to the
    # original hard-mask behaviour so e07's configuration is unchanged; e10 turns them on.
    copy_paste_soft_carve: bool = False
    copy_paste_soft_margin: float = 2.0
    copy_paste_preserve_intensity: bool = False
    copy_paste_radial: bool = False
    procedural_crack_enabled: bool = False


@dataclass
class TrainSettings:
    planner: str = "nnUNetPlannerResEncL"
    plans: str = "nnUNetResEncUNetLPlans"
    configuration: str = "3d_fullres"
    architecture: str = "resenc"          # resenc (the plans' network) | primus_m | primus_v2m (training/nnunet_trainer_arch.py)
    num_epochs: int = 1000
    oversample_foreground_percent: float = 0.67
    case_oversample_factor: int = 8
    rare_label_idx: int = RARE_LABEL_IDX
    aug: AugSettings = field(default_factory=AugSettings)


@dataclass
class Settings:
    loss: LossSettings = field(default_factory=LossSettings)
    train: TrainSettings = field(default_factory=TrainSettings)


def load_settings() -> Settings:
    """Load loss + training settings, YAML overriding the built-in defaults."""
    loss_cfg = _load_yaml("loss.yaml")
    train_cfg = _load_yaml("training.yaml")

    ls = LossSettings()
    ls.lambda_ce = float(loss_cfg.get("lambda_ce", ls.lambda_ce))
    ls.lambda_dice = float(loss_cfg.get("lambda_dice", ls.lambda_dice))
    wce = loss_cfg.get("weighted_ce", {}) or {}
    ls.weighted_ce = bool(wce.get("enabled", ls.weighted_ce))
    ls.rare_class_weight = float(wce.get("rare_class_weight", ls.rare_class_weight))
    if "coverage_weights" in wce:
        ls.coverage_weights = {int(k): float(v) for k, v in wce["coverage_weights"].items()}
    skel = loss_cfg.get("skeleton_recall", {}) or {}
    ls.skel_enabled = bool(skel.get("enabled", ls.skel_enabled))
    ls.lambda_skel = float(skel.get("weight", ls.lambda_skel))
    ls.skel_every_n = int(skel.get("every_n_steps", ls.skel_every_n))
    ls.skel_downsample = int(skel.get("downsample_factor", ls.skel_downsample))
    bd = loss_cfg.get("boundary_loss", {}) or {}
    ls.boundary_enabled = bool(bd.get("enabled", ls.boundary_enabled))
    ls.lambda_boundary = float(bd.get("weight", ls.lambda_boundary))
    ls.boundary_warmup_epochs = int(bd.get("warmup_epochs", ls.boundary_warmup_epochs))
    ls.boundary_every_n = int(bd.get("every_n_steps", ls.boundary_every_n))
    ls.boundary_downsample = int(bd.get("downsample_factor", ls.boundary_downsample))
    blob = loss_cfg.get("blob_loss", {}) or {}
    ls.blob_enabled = bool(blob.get("enabled", ls.blob_enabled))
    ls.lambda_blob = float(blob.get("weight", ls.lambda_blob))
    ls.blob_every_n = int(blob.get("every_n_steps", ls.blob_every_n))
    ls.blob_classes = list(blob.get("classes", ls.blob_classes))
    ft = loss_cfg.get("focal_tversky", {}) or {}
    ls.tversky_enabled = bool(ft.get("enabled", ls.tversky_enabled))
    ls.lambda_tversky = float(ft.get("weight", ls.lambda_tversky))
    ls.tversky_alpha = float(ft.get("alpha", ls.tversky_alpha))
    ls.tversky_beta = float(ft.get("beta", ls.tversky_beta))
    ls.tversky_gamma = float(ft.get("gamma", ls.tversky_gamma))
    ls.tversky_every_n = int(ft.get("every_n_steps", ls.tversky_every_n))
    ls.tversky_classes = list(ft.get("classes", ls.tversky_classes))

    ts = TrainSettings()
    ts.planner = str(train_cfg.get("planner", ts.planner))
    ts.plans = str(train_cfg.get("plans", ts.plans))
    ts.configuration = str(train_cfg.get("configuration", ts.configuration))
    ts.architecture = str(train_cfg.get("architecture", ts.architecture))
    ts.num_epochs = int(train_cfg.get("num_epochs", ts.num_epochs))
    imb = train_cfg.get("imbalance", {}) or {}
    ts.oversample_foreground_percent = float(
        imb.get("oversample_foreground_percent", ts.oversample_foreground_percent)
    )
    ts.case_oversample_factor = int(imb.get("case_oversample_factor", ts.case_oversample_factor))
    ts.rare_label_idx = int(imb.get("rare_label_idx", ts.rare_label_idx))
    aug = train_cfg.get("augmentation", {}) or {}
    ts.aug.disable_longitudinal_mirror = bool(
        aug.get("disable_longitudinal_mirror", ts.aug.disable_longitudinal_mirror)
    )
    ts.aug.longitudinal_axis = int(aug.get("longitudinal_axis", ts.aug.longitudinal_axis))
    cp = aug.get("copy_paste_rare", {}) or {}
    ts.aug.copy_paste_enabled = bool(cp.get("enabled", ts.aug.copy_paste_enabled))
    ts.aug.copy_paste_max = int(cp.get("max_paste_per_patch", ts.aug.copy_paste_max))
    ts.aug.copy_paste_soft_carve = bool(cp.get("soft_carve", ts.aug.copy_paste_soft_carve))
    ts.aug.copy_paste_soft_margin = float(cp.get("soft_margin_vx", ts.aug.copy_paste_soft_margin))
    ts.aug.copy_paste_preserve_intensity = bool(
        cp.get("preserve_intensity", ts.aug.copy_paste_preserve_intensity)
    )
    ts.aug.copy_paste_radial = bool(cp.get("radial_placement", ts.aug.copy_paste_radial))
    pc = aug.get("procedural_crack", {}) or {}
    ts.aug.procedural_crack_enabled = bool(pc.get("enabled", ts.aug.procedural_crack_enabled))

    return Settings(loss=ls, train=ts)
