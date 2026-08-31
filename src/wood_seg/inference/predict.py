"""Predict a whole log and export it for correction in 3D Slicer.

Wraps ``nnUNetv2_predict`` (which already tiles the volume, so no manual chunking is
needed) and produces, for each input log:

* ``<case>.nii.gz``      — the raw nnU-Net labelmap
* ``<case>.seg.nrrd``    — named/coloured segmentation for Slicer (unless disabled)
* (optional) postprocessed labelmap via the rule-based cleanup
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Union

from wood_seg import config
from wood_seg.config import load_settings
from wood_seg.data.dicom import dicom_to_nifti, looks_like_dicom
from wood_seg.env import ensure_env

PathLike = Union[str, Path]


def _fold_args(fold: Union[int, str]) -> list:
    """Split a fold spec into nnU-Net ``-f`` arguments.

    ``"0"`` -> one fold; ``"0 1 2 3 4"`` -> 5-fold ensemble; ``"all"`` -> the
    fold_all model (trained on all data). nnU-Net accepts all three forms.
    """
    parts = str(fold).split()
    return parts if parts else ["0"]


def _stage_input(input_path: Path, in_dir: Path) -> str:
    """Place the CT as ``<case>_0000.nii.gz`` in *in_dir*; return the case id."""
    in_dir.mkdir(parents=True, exist_ok=True)
    if looks_like_dicom(input_path):
        case_id = input_path.stem if input_path.is_file() else input_path.name
        dicom_to_nifti(input_path, in_dir / f"{case_id}_0000.nii.gz")
    else:
        name = input_path.name
        for ext in (".nii.gz", ".nii"):
            if name.endswith(ext):
                case_id = name[: -len(ext)]
                break
        else:
            raise ValueError(f"Unsupported input: {input_path}")
        if case_id.endswith("_0000"):
            case_id = case_id[: -len("_0000")]
        shutil.copyfile(input_path, in_dir / f"{case_id}_0000.nii.gz")
    return case_id


def _postprocess_inplace(labelmap_path: Path) -> None:
    import nibabel as nib
    import numpy as np

    from wood_seg.postprocessing.rules import postprocess

    nii = nib.load(str(labelmap_path))
    cleaned, stats = postprocess(np.asarray(nii.dataobj).astype(np.uint8))
    nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), nii.affine, nii.header), str(labelmap_path))
    print(f"[predict] postprocess changes: {stats}")


def predict_log(
    input_path: PathLike,
    output_dir: PathLike,
    configuration: Optional[str] = None,
    fold: Union[int, str] = 0,
    trainer: str = "nnUNetTrainerWoodDefect",
    plans: Optional[str] = None,
    checkpoint: Optional[str] = None,
    save_probabilities: bool = False,
    do_postprocess: bool = False,
    export_slicer: bool = True,
    num_preprocess_workers: Optional[int] = None,
    num_export_workers: Optional[int] = None,
    device: str = "cuda",
    dataset_id: Optional[int] = None,
) -> dict:
    ensure_env()
    settings = load_settings()
    configuration = configuration or settings.train.configuration
    plans = plans or settings.train.plans
    # Must be overridable: a self-training round trains into its own dataset (e.g. 11),
    # and defaulting to config.DATASET_ID would silently predict with the gold-only
    # Dataset001 model instead of the one just trained.
    dataset_id = config.DATASET_ID if dataset_id is None else dataset_id

    input_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = out_dir / "_input"
    case_id = _stage_input(input_path, in_dir)

    cmd = [
        "nnUNetv2_predict",
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-d", str(dataset_id),
        "-c", configuration,
        "-f", *_fold_args(fold),
        "-tr", trainer,
        "-p", plans,
        "-device", device,
    ]
    if checkpoint:
        cmd += ["-chk", checkpoint]
    if save_probabilities:
        cmd += ["--save_probabilities"]
    if num_preprocess_workers is not None:
        cmd += ["-npp", str(num_preprocess_workers)]
    if num_export_workers is not None:
        cmd += ["-nps", str(num_export_workers)]

    print(f"[predict] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=os.environ.copy())

    labelmap = out_dir / f"{case_id}.nii.gz"
    if not labelmap.exists():
        raise FileNotFoundError(f"Expected prediction not found: {labelmap}")

    if do_postprocess:
        _postprocess_inplace(labelmap)

    result = {"case_id": case_id, "labelmap": labelmap, "ct": in_dir / f"{case_id}_0000.nii.gz"}
    if export_slicer:
        from wood_seg.inference.slicer import to_slicer

        seg = to_slicer(labelmap, out_dir / f"{case_id}.seg.nrrd", ct_path=result["ct"])
        result["slicer"] = seg
    return result
