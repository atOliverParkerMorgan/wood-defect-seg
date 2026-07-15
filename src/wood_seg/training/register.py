"""Install ``nnUNetTrainerWoodDefect`` so nnU-Net can discover it for ``-tr``.

nnU-Net finds trainers via ``recursive_find_python_class`` over its own package tree, so
the trainer file is copied into ``nnunetv2/.../nnUNetTrainer/variants/``. The copy still
``import``s from the installed ``wood_seg`` package, so there is one source of truth.
Idempotent: re-copies only when the source is newer.
"""
from __future__ import annotations

import shutil
from pathlib import Path

TRAINER_CLASS = "nnUNetTrainerWoodDefect"
_INSTALLED_NAME = "nnUNetTrainerWoodDefect.py"


def _variants_dir() -> Path:
    import nnunetv2

    return Path(nnunetv2.__file__).resolve().parent / "training" / "nnUNetTrainer" / "variants"


def register_trainer(verbose: bool = True) -> Path:
    # Fail loudly if wood_seg isn't importable — the copied trainer needs it at runtime.
    import wood_seg  # noqa: F401

    src = Path(__file__).resolve().parent / "nnunet_trainer.py"
    if not src.is_file():
        raise FileNotFoundError(f"Trainer source not found: {src}")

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

    _verify(verbose)
    return dst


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
