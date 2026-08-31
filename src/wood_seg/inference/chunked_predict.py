"""Predict oversized logs in longitudinal chunks, then stitch the labels back together.

Some CT volumes are large enough that nnU-Net's post-inference step (resample the
averaged probabilities back to the scan's native resolution, then argmax + write) needs
more RAM than a GPU node has (~62GB here) — independent of fold count or worker
concurrency, since it's a property of the volume itself. A CPU node with more RAM is
~100x slower, which can turn an 8-minute GPU job into a 15+ hour one that blows any
walltime limit.

The fix: split the CT along its longest axis into ``n_splits`` overlapping sub-volumes
(reusing the same logic ``wood_seg.data.split_volumes`` uses to enlarge the training
pool), predict each one independently (each is small enough to fit), then stitch the
non-overlapping "core" of each prediction back into one full-size labelmap. Wood logs are
long and thin, so splitting along the trunk axis rarely cuts through a single defect in a
way overlap + human review in Slicer can't handle.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union

import nibabel as nib
import numpy as np

from wood_seg.data.split_volumes import find_split_axis, get_split_ranges
from wood_seg.inference.predict import _postprocess_inplace, _stage_input, predict_log

PathLike = Union[str, Path]


def _shift_affine(affine: np.ndarray, axis: int, start: int) -> np.ndarray:
    new_affine = affine.copy()
    new_affine[:3, 3] += start * affine[:3, axis]
    return new_affine


def get_core_ranges(total: int, n_splits: int) -> List[Tuple[int, int]]:
    """The same partition as ``get_split_ranges`` but WITHOUT overlap padding — the
    "core" of each part, used to reassemble a full volume without double-counting or
    gapping the overlapped regions."""
    base, rem = divmod(total, n_splits)
    ranges, pos = [], 0
    for i in range(n_splits):
        chunk = base + (1 if i < rem else 0)
        ranges.append((pos, pos + chunk))
        pos += chunk
    return ranges


def predict_log_chunked(
    input_path: PathLike,
    output_dir: PathLike,
    *,
    n_splits: int = 2,
    overlap: int = 20,
    split_axis: Union[int, str] = "auto",
    configuration: Optional[str] = None,
    fold: Union[int, str] = 0,
    trainer: str = "nnUNetTrainerWoodDefect",
    plans: Optional[str] = None,
    do_postprocess: bool = False,
    export_slicer: bool = True,
    num_preprocess_workers: Optional[int] = None,
    num_export_workers: Optional[int] = None,
    device: str = "cuda",
    dataset_id: Optional[int] = None,
) -> dict:
    """Like ``predict_log``, but splits the volume into *n_splits* overlapping chunks
    along its longest axis, predicts each independently, and stitches the labels back
    into one full-size labelmap — for volumes too large to predict in one shot."""
    input_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = out_dir / "_input"
    print(f"[predict-chunked] staging input {input_path.name}...", flush=True)
    case_id = _stage_input(input_path, in_dir)
    full_ct_path = in_dir / f"{case_id}_0000.nii.gz"
    print(f"[predict-chunked] {case_id}: staged, loading full volume...", flush=True)

    full_nii = nib.load(str(full_ct_path))
    full_shape = full_nii.shape
    ax = find_split_axis(full_shape) if split_axis == "auto" else int(split_axis)
    split_ranges = get_split_ranges(full_shape[ax], n_splits, overlap)
    core_ranges = get_core_ranges(full_shape[ax], n_splits)

    print(f"[predict-chunked] {case_id}: splitting axis={ax} shape={full_shape} "
          f"into {n_splits} part(s), overlap={overlap}", flush=True)

    tmp_root = Path(tempfile.mkdtemp(prefix=f"{case_id}_chunks_", dir=str(out_dir)))
    try:
        full_img = np.asarray(full_nii.dataobj)
        print(f"[predict-chunked] {case_id}: full volume loaded into memory", flush=True)
        core_labels = []
        for i, (start, end) in enumerate(split_ranges):
            part_id = f"{case_id}_part{i}"
            # Staged OUTSIDE part_out/_input/ — predict_log's own _stage_input copies
            # into part_out/_input/ itself; staging directly there would make it copy
            # the file onto itself (shutil.SameFileError).
            part_src = tmp_root / f"{part_id}_0000.nii.gz"
            part_out = tmp_root / part_id

            sl = [slice(None)] * full_img.ndim
            sl[ax] = slice(start, end)
            sub_img = np.asarray(full_img[tuple(sl)])
            affine = _shift_affine(full_nii.affine, ax, start)
            nib.save(nib.Nifti1Image(sub_img, affine, full_nii.header), str(part_src))

            print(f"[predict-chunked] ({i + 1}/{n_splits}) {part_id}: "
                  f"predicting range [{start}:{end}] on axis {ax}", flush=True)
            predict_log(
                part_src, part_out,
                configuration=configuration, fold=fold, trainer=trainer, plans=plans,
                do_postprocess=False, export_slicer=False,
                num_preprocess_workers=num_preprocess_workers,
                num_export_workers=num_export_workers, device=device,
                dataset_id=dataset_id,
            )
            part_label = np.asarray(
                nib.load(str(part_out / f"{part_id}.nii.gz")).dataobj
            ).astype(np.uint8)

            core_start, core_end = core_ranges[i]
            local_start, local_end = core_start - start, core_end - start
            core_sl = [slice(None)] * part_label.ndim
            core_sl[ax] = slice(local_start, local_end)
            core_labels.append(np.asarray(part_label[tuple(core_sl)]))
            print(f"[predict-chunked] ({i + 1}/{n_splits}) {part_id}: done", flush=True)

        print(f"[predict-chunked] {case_id}: stitching {n_splits} part(s)...", flush=True)
        stitched = np.concatenate(core_labels, axis=ax)
        if stitched.shape != full_shape:
            raise RuntimeError(
                f"stitched shape {stitched.shape} != original {full_shape} — "
                "split/core range bookkeeping bug"
            )

        labelmap = out_dir / f"{case_id}.nii.gz"
        nib.save(nib.Nifti1Image(stitched, full_nii.affine, full_nii.header), str(labelmap))
        print(f"[predict-chunked] {case_id}: stitched labelmap written", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if do_postprocess:
        print(f"[predict-chunked] {case_id}: postprocessing...", flush=True)
        _postprocess_inplace(labelmap)

    result = {"case_id": case_id, "labelmap": labelmap, "ct": full_ct_path}
    if export_slicer:
        from wood_seg.inference.slicer import to_slicer

        print(f"[predict-chunked] {case_id}: exporting to Slicer...", flush=True)
        seg = to_slicer(labelmap, out_dir / f"{case_id}.seg.nrrd", ct_path=full_ct_path)
        result["slicer"] = seg
    print(f"[predict-chunked] {case_id}: done", flush=True)
    return result
