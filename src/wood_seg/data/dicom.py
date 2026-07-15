"""Convert a DICOM/IMA series (directory or .zip) into a single NIfTI volume."""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Union

import SimpleITK as sitk

PathLike = Union[str, Path]
DICOM_EXTS = {".dcm", ".ima"}


def _find_dicom_dir(root: Path) -> Path:
    """Return the sub-directory that holds a readable GDCM series (or *root*)."""
    reader = sitk.ImageSeriesReader()
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for d in candidates:
        try:
            if reader.GetGDCMSeriesIDs(str(d)):
                return d
        except Exception:
            continue
    for d in candidates:
        try:
            if any(p.is_file() and p.suffix.lower() in DICOM_EXTS for p in d.iterdir()):
                return d
        except Exception:
            continue
    return root


def _read_series(dicom_dir: Path) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if series_ids:
        files = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
    else:
        files = [
            str(p)
            for p in sorted(dicom_dir.rglob("*"))
            if p.is_file() and (p.suffix.lower() in DICOM_EXTS or p.suffix == "")
        ]
    if not files:
        raise FileNotFoundError(f"No DICOM series found under {dicom_dir}")
    reader.SetFileNames(files)
    return reader.Execute()


def looks_like_dicom(src: PathLike) -> bool:
    """Heuristic: a .zip, or a directory containing DICOM/IMA files."""
    src = Path(src)
    if src.is_file():
        return src.suffix.lower() == ".zip"
    if src.is_dir():
        reader = sitk.ImageSeriesReader()
        try:
            if reader.GetGDCMSeriesIDs(str(src)):
                return True
        except Exception:
            pass
        return any(
            p.is_file() and p.suffix.lower() in DICOM_EXTS for p in src.rglob("*")
        )
    return False


def dicom_to_nifti(src: PathLike, out_path: PathLike) -> Path:
    """Read a DICOM series from *src* (dir or .zip) and write *out_path* (.nii.gz)."""
    src = Path(src)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp = None
    try:
        if src.is_file() and src.suffix.lower() == ".zip":
            tmp = Path(tempfile.mkdtemp(prefix="woodseg_dicom_"))
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            search_dir = tmp
        elif src.is_dir():
            search_dir = src
        else:
            raise ValueError(f"Expected a DICOM directory or .zip, got: {src}")

        image = _read_series(_find_dicom_dir(search_dir))
        sitk.WriteImage(image, str(out_path))
        return out_path
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
