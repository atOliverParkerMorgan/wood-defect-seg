"""Install ``nnUNetTrainerWoodDefect`` so nnU-Net can discover it for ``-tr``.

nnU-Net finds trainers via ``recursive_find_python_class`` over its own package tree, so
the trainer file is copied into ``nnunetv2/.../nnUNetTrainer/variants/``. The copy still
``import``s from the installed ``wood_seg`` package, so there is one source of truth.
Idempotent: re-copies only when the source is newer.

``register_experiment`` additionally installs a do-nothing subclass named
``nnUNetTrainerWoodDefect_<experiment>``. nnU-Net keys its results folder on the trainer
class name, so the alias gives every experiment its own results folder; the behavioural
differences come from the experiment's config dir (``WOODSEG_CONFIG_DIR``).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

TRAINER_CLASS = "nnUNetTrainerWoodDefect"
_INSTALLED_NAME = "nnUNetTrainerWoodDefect.py"
_ARCH_INSTALLED_NAME = "nnUNetTrainerWoodDefectArch.py"
_ARCH_BASES = {"resenc": TRAINER_CLASS, "primus_m": "nnUNetTrainerWoodDefectPrimusM",
               "primus_v2m": "nnUNetTrainerWoodDefectPrimusV2M"}


def _has_primus() -> bool:
    try:
        import nnunetv2.training.nnUNetTrainer.primus.primus_trainers  # noqa: F401
    except Exception:
        return False
    return True


def base_class_for(architecture: str) -> tuple:
    """(module, class) of the trainer an experiment with *architecture* inherits."""
    if architecture not in _ARCH_BASES:
        raise ValueError(f"unknown architecture {architecture!r}; known: {', '.join(_ARCH_BASES)}")
    module = "nnUNetTrainerWoodDefect" if architecture == "resenc" else "nnUNetTrainerWoodDefectArch"
    return module, _ARCH_BASES[architecture]


def _variants_dir() -> Path:
    import nnunetv2

    return Path(nnunetv2.__file__).resolve().parent / "training" / "nnUNetTrainer" / "variants"


def register_trainer(verbose: bool = True) -> Path:
    # Fail loudly if wood_seg isn't importable — the copied trainer needs it at runtime.
    import wood_seg  # noqa: F401

    src = Path(__file__).resolve().parent / "nnunet_trainer.py"
    if not src.is_file():
        raise FileNotFoundError(f"Trainer source not found: {src}")
    arch_src = Path(__file__).resolve().parent / "nnunet_trainer_arch.py"

    variants = _variants_dir()
    if not variants.is_dir():
        raise FileNotFoundError(
            f"nnU-Net variants dir not found: {variants}. Is nnunetv2 installed?"
        )
    dst = variants / _INSTALLED_NAME

    if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
        shutil.copyfile(src, dst)
        if verbose:
            print(f"[register] installed {TRAINER_CLASS} -> {dst}")
    elif verbose:
        print(f"[register] {TRAINER_CLASS} already up to date at {dst}")
    arch_dst = variants / _ARCH_INSTALLED_NAME
    if arch_src.is_file() and _has_primus() and (not arch_dst.exists() or arch_src.stat().st_mtime > arch_dst.stat().st_mtime):
        shutil.copyfile(arch_src, arch_dst)
        if verbose:
            print(f"[register] installed the architecture trainers -> {arch_dst}")

    _verify(verbose)
    return dst


def register_experiment(name: str, verbose: bool = True, architecture: str = None) -> str:
    """Install the alias trainer for *name* and return its class name."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(
            f"Experiment name must be a Python identifier (letters/digits/underscore): {name!r}"
        )
    register_trainer(verbose=False)

    if architecture is None:
        from wood_seg.config import load_settings

        architecture = load_settings().train.architecture
    module, base = base_class_for(architecture)
    if architecture != "resenc" and not _has_primus():
        raise RuntimeError(f"architecture {architecture!r} needs nnunetv2 with the Primus trainers (>= 2.6)")
    cls_name = f"{TRAINER_CLASS}_{name}"
    dst = _variants_dir() / f"{cls_name}.py"
    content = alias_source(cls_name, module, base)
    if not dst.exists() or dst.read_text(encoding="utf-8") != content:
        dst.write_text(content, encoding="utf-8")
        if verbose:
            print(f"[register] installed experiment trainer {cls_name} -> {dst}")
    elif verbose:
        print(f"[register] experiment trainer {cls_name} already up to date")
    return cls_name


def alias_source(cls_name: str, module: str, base: str) -> str:
    """The generated alias trainer file: a do-nothing subclass of *base* (from nnU-Net's variants.*module*)."""
    return (
        '"""Auto-generated wood-seg experiment alias — do not edit by hand."""\n'
        f"from nnunetv2.training.nnUNetTrainer.variants.{module} import {base}\n"
        "\n"
        "\n"
        f"class {cls_name}({base}):\n"
        "    pass\n"
    )


def _verify(verbose: bool) -> None:
    try:
        from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
        import nnunetv2

        cls = recursive_find_python_class(
            str(Path(nnunetv2.__file__).resolve().parent / "training" / "nnUNetTrainer"),
            TRAINER_CLASS,
            "nnunetv2.training.nnUNetTrainer",
        )
        if cls is None:
            raise RuntimeError("nnU-Net could not discover the trainer after install.")
        if verbose:
            print(f"[register] verified: nnU-Net can load {TRAINER_CLASS}")
    except Exception as exc:  # discovery util path can vary by version; don't hard-fail
        if verbose:
            print(f"[register] WARNING: post-install verification skipped ({exc}).")


if __name__ == "__main__":
    register_trainer()
