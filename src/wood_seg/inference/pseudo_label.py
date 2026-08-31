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


def pseudo_label_one(
    src: PathLike,
    output_root: PathLike,
    *,
    fold: Union[int, str] = "0",
    trainer: str = "nnUNetTrainerWoodDefect",
    configuration: Optional[str] = None,
    plans: Optional[str] = None,
    do_postprocess: bool = True,
    export_slicer: bool = True,
    skip_existing: bool = True,
    num_preprocess_workers: Optional[int] = None,
    num_export_workers: Optional[int] = None,
    device: str = "cuda",
    n_splits: int = 1,
    overlap: int = 20,
    dataset_id: Optional[int] = None,
) -> dict:
    """Predict + stage ONE unlabeled log. Raises on failure — the caller decides whether
    to skip past it (a batch loop) or let a single Slurm array task fail on its own.

    ``n_splits > 1`` predicts the volume in longitudinal chunks and stitches the labels
    back together — for volumes too large to predict in one shot even on a GPU node
    (the export/resample step needs more RAM than the volume-as-a-whole allows,
    independent of fold count or worker concurrency)."""
    src = Path(src)
    output_root = Path(output_root)
    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cid = _case_id(src)
    case_out = output_root / cid
    labelmap = case_out / f"{cid}.nii.gz"
    ct = case_out / "_input" / f"{cid}_0000.nii.gz"

    if skip_existing and labelmap.exists() and ct.exists():
        print(f"[pseudo-label] {cid}: already predicted, skipping")
    elif n_splits > 1:
        from wood_seg.inference.chunked_predict import predict_log_chunked

        print(f"[pseudo-label] {cid}: predicting from {src.name} in {n_splits} chunk(s)")
        res = predict_log_chunked(
            src, case_out, n_splits=n_splits, overlap=overlap,
            configuration=configuration, fold=fold, trainer=trainer,
            plans=plans, do_postprocess=do_postprocess, export_slicer=export_slicer,
            num_preprocess_workers=num_preprocess_workers, num_export_workers=num_export_workers,
            device=device, dataset_id=dataset_id,
        )
        labelmap, ct = Path(res["labelmap"]), Path(res["ct"])
    else:
        print(f"[pseudo-label] {cid}: predicting from {src.name}")
        res = predict_log(
            src, case_out, configuration=configuration, fold=fold, trainer=trainer,
            plans=plans, do_postprocess=do_postprocess, export_slicer=export_slicer,
            num_preprocess_workers=num_preprocess_workers, num_export_workers=num_export_workers,
            device=device, dataset_id=dataset_id,
        )
        labelmap, ct = Path(res["labelmap"]), Path(res["ct"])

    staged_img = images_dir / f"{cid}_0000.nii.gz"
    staged_lbl = labels_dir / f"{cid}.nii.gz"
    shutil.copyfile(ct, staged_img)
    shutil.copyfile(labelmap, staged_lbl)
    return {"case_id": cid, "image": staged_img, "label": staged_lbl}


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
    num_preprocess_workers: Optional[int] = None,
    num_export_workers: Optional[int] = None,
    device: str = "cuda",
    dataset_id: Optional[int] = None,
) -> List[dict]:
    """Predict every log in *input_dir* in one process; stage CTs + labelmaps under
    *output_root*. Prefer the Slurm array approach (one case per job — see
    ``pseudo_label_one`` / ``scripts/submit_pseudo_array.sh``) when running many cases:
    it isolates each case's memory and runs them in parallel instead of sequentially."""
    input_dir = Path(input_dir)
    output_root = Path(output_root)
    cases = list(iter_unlabeled(input_dir))
    if not cases:
        raise FileNotFoundError(f"no logs (NIfTI / DICOM dir / .zip) found in {input_dir}")

    results: List[dict] = []
    failed: List[str] = []
    for k, src in enumerate(cases, 1):
        try:
            res = pseudo_label_one(
                src, output_root, fold=fold, trainer=trainer, configuration=configuration,
                plans=plans, do_postprocess=do_postprocess, export_slicer=export_slicer,
                skip_existing=skip_existing, num_preprocess_workers=num_preprocess_workers,
                num_export_workers=num_export_workers, device=device, dataset_id=dataset_id,
            )
            print(f"[pseudo-label] ({k}/{len(cases)}) {res['case_id']}: done")
            results.append(res)
        except Exception as exc:
            # One oversized case (OOM, corrupt input, ...) must not abort the whole
            # batch — the other ~30 cases here are independent and should still run.
            print(f"[pseudo-label] ({k}/{len(cases)}) {_case_id(src)}: FAILED - {exc}")
            failed.append(_case_id(src))

    print(f"[pseudo-label] {len(results)}/{len(cases)} case(s) staged in "
          f"{output_root / 'images'} + {output_root / 'labels'}")
    if failed:
        print(f"[pseudo-label] FAILED (retry individually, e.g. one array task or the "
              f"CPU fallback): {failed}")
    return results
