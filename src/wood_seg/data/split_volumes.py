"""Split each log along its longest axis into overlapping sub-volumes.

The training pool is tiny (a handful of logs). Splitting each log into ``n_splits``
longitudinal sections with a small overlap multiplies the number of training cases
while ``splits.py`` keeps all sections of one log in the same fold (no leakage).
Sub-volumes are named ``<case>_partN``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple, Union

import nibabel as nib
import numpy as np

from wood_seg import config

PathLike = Union[str, Path]


def find_split_axis(shape) -> int:
    return int(np.argmax(shape[:3]))


def get_split_ranges(total: int, n_splits: int, overlap: int) -> List[Tuple[int, int]]:
    base, rem = divmod(total, n_splits)
    ranges, pos = [], 0
    for i in range(n_splits):
        chunk = base + (1 if i < rem else 0)
        ranges.append((max(0, pos - overlap), min(total, pos + chunk + overlap)))
        pos += chunk
    return ranges


def shift_affine(affine: np.ndarray, axis: int, start: int) -> np.ndarray:
    """The affine of a crop that starts at voxel *start* along *axis*."""
    new_affine = affine.copy()
    new_affine[:3, 3] += start * affine[:3, axis]
    return new_affine


_shift_affine = shift_affine   # the older name (data.prepare imports it)


def split_case(img_path: Path, label_path: Path, case_id: str, axis, n_splits: int, overlap: int):
    img_nii = nib.load(str(img_path))
    lbl_nii = nib.load(str(label_path))
    img = np.asarray(img_nii.dataobj)
    lbl = np.asarray(lbl_nii.dataobj)

    ax = find_split_axis(img.shape) if axis == "auto" else int(axis)
    out = []
    for i, (start, end) in enumerate(get_split_ranges(img.shape[ax], n_splits, overlap)):
        sl = [slice(None)] * img.ndim
        sl[ax] = slice(start, end)
        sub_img = np.asarray(img[tuple(sl)])
        sub_lbl = np.asarray(lbl[tuple(sl)], dtype=np.uint8)
        affine = _shift_affine(img_nii.affine, ax, start)
        out.append(
            (
                nib.Nifti1Image(sub_img, affine, img_nii.header),
                nib.Nifti1Image(sub_lbl, affine, img_nii.header),
                f"{case_id}_part{i}",
            )
        )
    return out


def split_dataset(
    input_dataset: PathLike,
    output_dataset: PathLike,
    n_splits: int = 5,
    overlap_slices: int = 10,
    split_axis="auto",
) -> int:
    """Split every image/label pair in *input_dataset* into *output_dataset*."""
    input_dataset = Path(input_dataset)
    output_dataset = Path(output_dataset)
    images_in, labels_in = input_dataset / "imagesTr", input_dataset / "labelsTr"
    if not images_in.is_dir() or not labels_in.is_dir():
        raise FileNotFoundError(f"Expected imagesTr/ and labelsTr/ under {input_dataset}")

    images_out, labels_out = output_dataset / "imagesTr", output_dataset / "labelsTr"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    n_cases = 0
    for label_path in sorted(labels_in.glob("*.nii.gz")):
        case_id = label_path.name[: -len(".nii.gz")]
        img_path = images_in / f"{case_id}_0000.nii.gz"
        if not img_path.exists():
            print(f"[split] WARNING: no image for {case_id}, skipping")
            continue
        for sub_img, sub_lbl, new_id in split_case(
            img_path, label_path, case_id, split_axis, n_splits, overlap_slices
        ):
            nib.save(sub_img, str(images_out / f"{new_id}_0000.nii.gz"))
            nib.save(sub_lbl, str(labels_out / f"{new_id}.nii.gz"))
            n_cases += 1

    payload = {
        "channel_names": {str(k): v for k, v in config.CHANNEL_NAMES.items()},
        "labels": config.LABELS,
        "numTraining": n_cases,
        "file_ending": config.FILE_ENDING,
        "dataset_name": f"{config.DATASET_NAME}Split",
        "_split_info": {
            "n_splits": n_splits,
            "overlap_slices": overlap_slices,
            "split_axis": split_axis,
            "new_num_cases": n_cases,
        },
    }
    with open(output_dataset / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=True)

    print(f"[split] wrote {n_cases} sub-volume(s) to {output_dataset}")
    return n_cases
