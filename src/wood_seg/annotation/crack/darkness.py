"""How dark a voxel is against the wood around it.

Under a linear partial-volume model CT ≈ f·air + (1 − f)·wood, so the darkness
d = (w_local − CT) / (w_local − air) is the voxel's air fraction: d ≥ 0.5 is mostly air. The wood
level is local (a window of about 10 mm in-plane × 4 mm along the log), because wood is not one grey:
the dried sapwood band of stored logs is about −450 against −220 below it, and the unannotated logs
were scanned with other settings than the annotated ones. The per-log `meta.json` wood value is not
used: on logs whose labels call outside air "wood" (DUB_24, DUB_28) it sits near air.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi


def air_level(ct: np.ndarray, outside: np.ndarray, max_samples: int = 2_000_000) -> float:
    """5th percentile of the CT where *outside* (air around the log)."""
    vals = np.asarray(ct)[np.asarray(outside, bool)]
    if vals.size == 0:
        return float(np.min(ct))
    vals = vals[:: vals.size // max_samples + 1]
    return float(np.percentile(vals, 5))


def darkness(ct: np.ndarray, wood: np.ndarray, air: float) -> np.ndarray:
    ct = np.asarray(ct, np.float32)
    wood = np.asarray(wood, np.float32)
    return ((wood - ct) / np.maximum(wood - np.float32(air), 1.0)).astype(np.float32)


def _sizes(zooms: Sequence[float], axis: int, win_mm: Tuple[float, float]) -> Tuple[int, int, int]:
    return tuple(max(int(round((win_mm[1] if i == axis else win_mm[0]) / float(z))), 1) for i, z in enumerate(zooms))


def _masked_mean(ct: np.ndarray, trusted: np.ndarray, size, fallback: np.ndarray, min_share: float = 0.05) -> np.ndarray:
    w = trusted.astype(np.float32)
    num = ndi.uniform_filter(ct * w, size=size, mode="nearest")
    den = ndi.uniform_filter(w, size=size, mode="nearest")
    return np.where(den >= min_share, num / np.maximum(den, 1e-6), fallback).astype(np.float32)


def local_wood(ct: np.ndarray, material: np.ndarray, zooms: Sequence[float], axis: int, air: float,
               win_mm: Tuple[float, float] = (10.0, 4.0), dark_frac: float = 0.25) -> np.ndarray:
    """Mean grey of the wood around each voxel, cracks and air left out.

    Two passes: the first leaves out what is at least half air against the global wood level, so a
    dried band (darker than the rest, but far from air) still counts as wood; the second leaves out
    what is darker than *dark_frac* against the first pass, so a crack does not pull its own reference
    towards air.
    """
    ct = np.asarray(ct, np.float32)
    material = np.asarray(material, bool)
    size = _sizes(zooms, axis, win_mm)
    g = float(np.median(ct[material][:: max(int(material.sum()) // 2_000_000, 1)])) if material.any() else float(ct.max())
    glob = np.full(ct.shape, g, np.float32)
    w1 = _masked_mean(ct, material & (darkness(ct, glob, air) < 0.5), size, glob)
    return _masked_mean(ct, material & (darkness(ct, w1, air) < dark_frac), size, w1)


def slab_mean(vol: np.ndarray, axis: int, n: int) -> np.ndarray:
    """Mean over *n* neighbouring slices along the log: cracks continue along it, noise does not."""
    return ndi.uniform_filter1d(np.asarray(vol, np.float32), size=int(n), axis=axis, mode="nearest")
