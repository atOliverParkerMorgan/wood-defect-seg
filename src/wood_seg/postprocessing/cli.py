"""Apply the rule-based postprocessing to one prediction or a whole folder."""
from __future__ import annotations

from pathlib import Path
from typing import Union

from wood_seg.postprocessing.rules import postprocess

PathLike = Union[str, Path]


def _one(inp: Path, out: Path, params: dict) -> None:
    import nibabel as nib
    import numpy as np

    nii = nib.load(str(inp))
    arr = np.asarray(nii.dataobj).astype(np.uint8)
    cleaned, stats = postprocess(arr, **params)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), nii.affine, nii.header), str(out))
    print(f"[postprocess] {inp.name}: {stats}")


def postprocess_path(input_path: PathLike, output_path: PathLike, **params) -> None:
    """Postprocess a single ``.nii.gz`` or every ``.nii.gz`` in a directory."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        for f in sorted(input_path.glob("*.nii.gz")):
            _one(f, output_path / f.name, params)
    else:
        _one(input_path, output_path, params)
