"""Batch auto-labelling of unlabeled logs — the self-training / labelling front end.

Runs the trained model over every raw log in a directory and stages the results as an
``images/`` + ``labels/`` pair that can be

* corrected case-by-case in 3D Slicer (each case also gets its own ``.seg.nrrd``), or
* mixed straight into a training dataset for a self-training round::

      wood-seg prepare --images data/raw/images --images data/pseudo/images \\
                       --labels data/raw/labels --labels data/pseudo/labels \\
                       --dataset-id 11

Predictions are resumable: cases whose labelmap already exists are skipped, so a killed
Slurm job can simply be resubmitted.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterator, List, Optional, Union

from wood_seg.inference.predict import predict_log

PathLike = Union[str, Path]


def _case_id(path: Path) -> str:
    name = path.name
    for ext in (".nii.gz", ".nii", ".zip"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    if name.endswith("_0000"):
        name = name[: -len("_0000")]
    return name


def iter_unlabeled(input_dir: PathLike) -> Iterator[Path]:
    """Yield every raw log in *input_dir*: NIfTI file, DICOM directory, or .zip."""
    for p in sorted(Path(input_dir).iterdir()):
        if p.name.startswith((".", "_")):
            continue
        if p.is_dir() or p.name.endswith((".nii.gz", ".nii", ".zip")):
            yield p


def pseudo_label_dir(
    input_dir: PathLike,
    output_root: PathLike,
    *,
    fold: Union[int, str] = "0",
    trainer: str = "nnUNetTrainerWoodDefect",
    configuration: Optional[str] = None,
    plans: Optional[str] = None,
    do_postprocess: bool = True,
    export_slicer: bool = True,
    skip_existing: bool = True,
) -> List[dict]:
    """Predict every log in *input_dir*; stage CTs + labelmaps under *output_root*."""
    input_dir = Path(input_dir)
    output_root = Path(output_root)
    cases = list(iter_unlabeled(input_dir))
    if not cases:
        raise FileNotFoundError(f"no logs (NIfTI / DICOM dir / .zip) found in {input_dir}")

    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    results: List[dict] = []
    for k, src in enumerate(cases, 1):
        cid = _case_id(src)
        case_out = output_root / cid
        labelmap = case_out / f"{cid}.nii.gz"
        ct = case_out / "_input" / f"{cid}_0000.nii.gz"

        if skip_existing and labelmap.exists() and ct.exists():
            print(f"[pseudo-label] ({k}/{len(cases)}) {cid}: already predicted, skipping")
        else:
            print(f"[pseudo-label] ({k}/{len(cases)}) {cid}: predicting from {src.name}")
            res = predict_log(
                src, case_out, configuration=configuration, fold=fold, trainer=trainer,
                plans=plans, do_postprocess=do_postprocess, export_slicer=export_slicer,
            )
            labelmap, ct = Path(res["labelmap"]), Path(res["ct"])

        staged_img = images_dir / f"{cid}_0000.nii.gz"
        staged_lbl = labels_dir / f"{cid}.nii.gz"
        shutil.copyfile(ct, staged_img)
        shutil.copyfile(labelmap, staged_lbl)
        results.append({"case_id": cid, "image": staged_img, "label": staged_lbl})

    print(f"[pseudo-label] {len(results)} case(s) staged in {images_dir} + {labels_dir}")
    return results
