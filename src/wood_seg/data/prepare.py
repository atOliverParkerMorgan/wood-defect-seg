"""Build the nnU-Net raw dataset from (image, label) pairs.

Images may be NIfTI (``.nii.gz``) or a DICOM series (directory or ``.zip``).
Labels may be NIfTI labelmaps or 3D Slicer ``.seg.nrrd`` segmentations — no CVAT.
Case id is the label filename without its extension; the matching image is found
by that id. Writes ``Dataset001_WoodDefects/{imagesTr,labelsTr}`` + ``dataset.json``.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import nibabel as nib
import numpy as np

from wood_seg import config
from wood_seg.data.dicom import dicom_to_nifti, looks_like_dicom
from wood_seg.env import nnunet_dirs

PathLike = Union[str, Path]


@dataclass
class PreparedCase:
    case_id: str
    image: Path
    label: Path


def _case_id_from_label(path: Path) -> str:
    for ext in (".seg.nrrd", ".nii.gz", ".nrrd", ".nii"):
        if path.name.endswith(ext):
            return path.name[: -len(ext)]
    return path.stem


def _resolve_image(images_dir: Path, case_id: str) -> Optional[Path]:
    """Find the image for *case_id*: NIfTI, DICOM dir, or .zip."""
    for cand in (
        images_dir / f"{case_id}_0000.nii.gz",
        images_dir / f"{case_id}.nii.gz",
        images_dir / f"{case_id}_0000.nii",
        images_dir / f"{case_id}.nii",
        images_dir / f"{case_id}.zip",
        images_dir / case_id,
    ):
        if cand.exists():
            return cand
    return None


def _write_label_as_nifti(label_src: Path, out_path: Path) -> None:
    """Normalise a label file to a uint8 NIfTI labelmap."""
    if label_src.name.endswith((".seg.nrrd", ".nrrd")):
        from wood_seg.inference.slicer import from_slicer

        labelmap, affine = from_slicer(label_src)
        nib.save(nib.Nifti1Image(labelmap.astype(np.uint8), affine), str(out_path))
        return

    nii = nib.load(str(label_src))
    data = np.asanyarray(nii.dataobj)
    nib.save(nib.Nifti1Image(data.astype(np.uint8), nii.affine, nii.header), str(out_path))


def _write_dataset_json(ds_dir: Path, num_training: int, dataset_name: str) -> None:
    payload = {
        "channel_names": {str(k): v for k, v in config.CHANNEL_NAMES.items()},
        "labels": config.LABELS,
        "numTraining": int(num_training),
        "file_ending": config.FILE_ENDING,
        "dataset_name": dataset_name,
    }
    with open(ds_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=True)


def _as_dirs(value, what: str) -> List[Path]:
    dirs = [Path(p) for p in (value if isinstance(value, (list, tuple)) else [value])]
    for d in dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"{what} not found: {d}")
    return dirs


def crop_ignored_ends(image_path: Path, label_path: Path) -> int:
    """Crop an image/label pair to the slices without the ignore label; return slices removed.

    The trainer's losses are not written for an ignore label, so partially scanned log ends
    (label 7 on whole end slices) are cut out of a training case instead.
    """
    from wood_seg.annotation.volumes import infer_log_axis
    from wood_seg.data.split_volumes import _shift_affine

    lab_nii = nib.load(str(label_path))
    lab = np.asarray(lab_nii.dataobj)
    ignored = lab == config.IGNORE_LABEL
    if not ignored.any():
        return 0
    axis = infer_log_axis(lab.shape, lab_nii.header.get_zooms()[:3])
    other = tuple(i for i in range(3) if i != axis)
    kept = np.flatnonzero(~ignored.any(axis=other))
    if not kept.size:
        raise ValueError(f"{label_path}: every slice carries the ignore label")
    start, end = int(kept[0]), int(kept[-1]) + 1
    sl = [slice(None)] * 3
    sl[axis] = slice(start, end)
    sl = tuple(sl)
    if (lab[sl] == config.IGNORE_LABEL).any():
        raise ValueError(f"{label_path}: ignore label inside the log, not only on its end slices")
    img_nii = nib.load(str(image_path))
    img = np.asarray(img_nii.dataobj)[sl]
    new_affine = _shift_affine(lab_nii.affine, axis, start)
    nib.save(nib.Nifti1Image(img, new_affine, img_nii.header), str(image_path))
    nib.save(nib.Nifti1Image(lab[sl].astype(np.uint8), new_affine, lab_nii.header), str(label_path))
    return lab.shape[axis] - (end - start)


def prepare_dataset(
    images_dir: Union[PathLike, List[PathLike]],
    labels_dir: Union[PathLike, List[PathLike]],
    out_root: Optional[PathLike] = None,
    dataset_id: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> List[PreparedCase]:
    """Convert/copy all (image, label) pairs into the nnU-Net raw dataset.

    ``images_dir`` / ``labels_dir`` may each be a list of directories — used to mix
    gold labels with pseudo-labels for self-training. On duplicate case ids the FIRST
    directory wins, so list gold dirs before pseudo dirs. ``dataset_id`` /
    ``dataset_name`` override the configured dataset (e.g. id 11 for the combined
    gold+pseudo dataset, keeping Dataset001 gold-only).
    """
    images_dirs = _as_dirs(images_dir, "images_dir")
    labels_dirs = _as_dirs(labels_dir, "labels_dir")

    ds_name = dataset_name or config.DATASET_NAME
    ds_folder = (
        f"Dataset{dataset_id:03d}_{ds_name}" if dataset_id is not None else config.DATASET_FOLDER
    )
    ds_dir = nnunet_dirs(out_root)["nnUNet_raw"] / ds_folder
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    label_files: List[Path] = []
    for directory in labels_dirs:
        for pattern in ("*.seg.nrrd", "*.nrrd", "*.nii.gz", "*.nii"):
            label_files.extend(sorted(directory.glob(pattern)))
    # de-duplicate by case id (prefer the first match in dir order, then pattern order)
    seen: set = set()
    prepared: List[PreparedCase] = []

    for label_path in label_files:
        case_id = _case_id_from_label(label_path)
        if case_id in seen:
            continue
        seen.add(case_id)

        image_src = None
        for directory in images_dirs:
            image_src = _resolve_image(directory, case_id)
            if image_src is not None:
                break
        if image_src is None:
            dirs_str = ", ".join(str(d) for d in images_dirs)
            print(f"[prepare] WARNING: no image for '{case_id}' in {dirs_str}, skipping")
            continue

        out_img = images_tr / f"{case_id}_0000.nii.gz"
        out_lbl = labels_tr / f"{case_id}.nii.gz"

        if looks_like_dicom(image_src):
            dicom_to_nifti(image_src, out_img)
        elif image_src.suffix.lower() in (".nii",) or image_src.name.endswith(".nii.gz"):
            shutil.copyfile(image_src, out_img)
        else:
            print(f"[prepare] WARNING: unrecognised image '{image_src}', skipping")
            continue

        _write_label_as_nifti(label_path, out_lbl)
        removed = crop_ignored_ends(out_img, out_lbl)
        if removed:
            print(f"[prepare] {case_id}: cropped {removed} partially scanned end slice(s)")
        prepared.append(PreparedCase(case_id, out_img, out_lbl))
        print(f"[prepare] {case_id}: image + label written")

    _write_dataset_json(ds_dir, len(prepared), ds_name)
    print(f"[prepare] wrote {len(prepared)} case(s) to {ds_dir}")
    return prepared
