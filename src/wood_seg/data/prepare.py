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


def _write_dataset_json(ds_dir: Path, num_training: int) -> None:
    payload = {
        "channel_names": {str(k): v for k, v in config.CHANNEL_NAMES.items()},
        "labels": config.LABELS,
        "numTraining": int(num_training),
        "file_ending": config.FILE_ENDING,
        "dataset_name": config.DATASET_NAME,
    }
    with open(ds_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=True)


def prepare_dataset(
    images_dir: PathLike,
    labels_dir: PathLike,
    out_root: Optional[PathLike] = None,
) -> List[PreparedCase]:
    """Convert/copy all (image, label) pairs into the nnU-Net raw dataset."""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"labels_dir not found: {labels_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images_dir not found: {images_dir}")

    ds_dir = nnunet_dirs(out_root)["nnUNet_raw"] / config.DATASET_FOLDER
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    label_files: List[Path] = []
    for pattern in ("*.seg.nrrd", "*.nrrd", "*.nii.gz", "*.nii"):
        label_files.extend(sorted(labels_dir.glob(pattern)))
    # de-duplicate by case id (prefer the first match order above)
    seen: set = set()
    prepared: List[PreparedCase] = []

    for label_path in label_files:
        case_id = _case_id_from_label(label_path)
        if case_id in seen:
            continue
        seen.add(case_id)

        image_src = _resolve_image(images_dir, case_id)
        if image_src is None:
            print(f"[prepare] WARNING: no image for '{case_id}' in {images_dir}, skipping")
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
        prepared.append(PreparedCase(case_id, out_img, out_lbl))
        print(f"[prepare] {case_id}: image + label written")

    _write_dataset_json(ds_dir, len(prepared))
    print(f"[prepare] wrote {len(prepared)} case(s) to {ds_dir}")
    return prepared
