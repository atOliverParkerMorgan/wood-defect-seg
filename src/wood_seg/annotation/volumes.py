"""Volume IO and log geometry shared by the annotation pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple, Union

import nibabel as nib
import numpy as np

PathLike = Union[str, Path]

LABEL_BACKGROUND = 0
LABEL_WOOD = 1
LABEL_BARK = 4
LABEL_ROT = 3
LABEL_CRACK = 5
LABEL_INSECT = 6
# Classes reviewed component by component. Healthy wood is whatever is left inside the log.
REVIEW_CLASSES = (2, 3, 4, 5, 6)


@dataclass
class Volume:
    data: np.ndarray
    affine: np.ndarray
    zooms: Tuple[float, float, float]


def load(path: PathLike, dtype=None) -> Volume:
    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj)
    if dtype is not None:
        data = data.astype(dtype, copy=False)
    zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
    return Volume(data, nii.affine, zooms)


def save_labels(path: PathLike, data: np.ndarray, affine: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), str(path))
    return path


def infer_log_axis(shape: Sequence[int], zooms: Sequence[float]) -> int:
    """The log's long axis: the odd one out of a square cross-section, else the finest spacing."""
    dims = list(shape[:3])
    for ax in range(3):
        a, b = (dims[i] for i in range(3) if i != ax)
        if a == b and dims[ax] != a:
            return ax
    return int(np.argmin(zooms[:3]))


@dataclass
class LogGeometry:
    axis: int
    center: np.ndarray  # (n_slices, 2) in-plane centre in voxels, NaN on empty slices
    radius: np.ndarray  # (n_slices,) equivalent-circle radius in in-plane voxels

    @classmethod
    def from_labels(cls, labels: np.ndarray, axis: int) -> "LogGeometry":
        inside = np.moveaxis(labels > 0, axis, 0)
        n = inside.shape[0]
        center = np.full((n, 2), np.nan)
        radius = np.full(n, np.nan)
        for i in range(n):
            rows, cols = np.nonzero(inside[i])
            if rows.size:
                center[i] = (rows.mean(), cols.mean())
                radius[i] = np.sqrt(rows.size / np.pi)
        return cls(axis, center, radius)

    def radial_position(self, point: Sequence[float]) -> float:
        """Distance from the log axis as a fraction of the local radius (0 = pith, 1 = surface)."""
        p = np.asarray(point, dtype=float)
        i = int(np.clip(round(p[self.axis]), 0, len(self.radius) - 1))
        r = self.radius[i]
        if not np.isfinite(r) or r == 0:
            return float("nan")
        return float(np.linalg.norm(np.delete(p, self.axis) - self.center[i]) / r)


def _sample(values: np.ndarray, max_samples: int) -> np.ndarray:
    if values.size > max_samples:
        values = values[:: values.size // max_samples + 1]
    return values


def ct_window(ct: np.ndarray, inside: np.ndarray, lo: float = 1.0, hi: float = 99.0,
              max_samples: int = 2_000_000) -> Tuple[float, float]:
    vals = _sample(ct[inside], max_samples)
    if vals.size == 0:
        return float(ct.min()), float(ct.max())
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


def wood_stats(ct: np.ndarray, wood: np.ndarray, max_samples: int = 2_000_000) -> Tuple[float, float]:
    """Median and interquartile range of healthy wood, used to normalise intensities per log.

    The unannotated logs were scanned with a different protocol from the annotated ones, so
    absolute grey values do not transfer between them; values relative to the log's own
    healthy wood do.
    """
    vals = _sample(ct[wood], max_samples).astype(np.float64)
    if vals.size == 0:
        return 0.0, 1.0
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return float(q50), float(max(q75 - q25, 1e-6))
