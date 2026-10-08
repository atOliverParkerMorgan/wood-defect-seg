"""Find the slices of a scan that hold the full log cross-section, and mark the rest "ignore".

At both ends of a whole-log scan the log enters or leaves the field of view: only part of the
cross-section is there and the CT is blurred. The annotated logs contain no such slices, so the
models never learned them and labels there are unreliable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from wood_seg import config

STRUCT8 = np.ones((3, 3), dtype=bool)
# Clean ends of the annotated logs dip to 0.856 of their reference in CT area (label area
# stays above 0.94), so 0.9 would cut them; 0.8 leaves headroom and moves real cuts 2-5 slices.
DEFAULT_T = 0.8


def cross_section_areas(ct: np.ndarray, axis: int, max_samples: int = 2_000_000) -> np.ndarray:
    """Per slice, the voxel count of the largest connected region above the Otsu threshold."""
    from skimage.filters import threshold_otsu

    slices = np.moveaxis(ct, axis, 0)
    n = slices.shape[0]
    flat = ct.ravel(order="K")
    sample = flat[:: max(flat.size // max_samples, 1)]
    if sample.min() == sample.max():
        return np.full(n, float(slices[0].size))
    thr = threshold_otsu(sample)
    areas = np.zeros(n)
    for i in range(n):
        lab, k = ndimage.label(slices[i] > thr, structure=STRUCT8)
        if k:
            areas[i] = np.bincount(lab.ravel())[1:].max()
    return areas


def _references(areas: np.ndarray) -> Tuple[float, float]:
    """Median area 10-25 % of the length in from each end, so a tapering log is judged locally."""
    n = len(areas)
    lo, hi = max(1, int(0.10 * n)), max(2, int(0.25 * n))
    return float(np.median(areas[lo:hi])), float(np.median(areas[n - hi:n - lo]))


def valid_range(areas: np.ndarray, slice_mm: float, t: float = DEFAULT_T,
                margin_mm: float = 5.0) -> Tuple[int, int]:
    """Half-open ``[start, end)`` of slices whose cross-section is complete.

    Only the ends are cut; an interior dip never shrinks the range. An end that had partial
    slices loses a further *margin_mm* to the blurred transition.
    """
    areas = np.asarray(areas, dtype=float)
    n = len(areas)
    ref_start, ref_end = _references(areas)
    ok_start = np.flatnonzero(areas >= t * ref_start)
    ok_end = np.flatnonzero(areas >= t * ref_end)
    if not ok_start.size or not ok_end.size:
        raise ValueError("no valid slices")
    start, end = int(ok_start[0]), int(ok_end[-1]) + 1
    m = math.ceil(margin_mm / slice_mm)
    if start > 0:
        start += m
    if end < n:
        end -= m
    if start >= end:
        raise ValueError("no valid slices")
    return start, end


def range_doc(areas: np.ndarray, slice_mm: float, axis: int, t: float = DEFAULT_T,
              margin_mm: float = 5.0) -> dict:
    areas = np.asarray(areas, dtype=float)
    start, end = valid_range(areas, slice_mm, t, margin_mm)
    ref_start, ref_end = _references(areas)
    n = len(areas)
    centre = float(np.median(areas[n // 4: n - n // 4])) if n >= 4 else float(np.median(areas))
    # A reference well below the log's centre suggests the partial region reaches into the
    # reference window (e.g. an obliquely cut end), so that end deserves a look on the QA page.
    warn = [side for side, ref in (("start", ref_start), ("end", ref_end)) if ref < 0.85 * centre]
    return {"axis": int(axis), "n_slices": int(n), "start": start, "end": end,
            "cut_start": start, "cut_end": n - end, "slice_mm": float(slice_mm), "t": t,
            "margin_mm": margin_mm, "ref_start": ref_start, "ref_end": ref_end, "warn": warn,
            "areas": [float(a) for a in areas]}


def qa_picks(start: int, end: int, n: int) -> List[Tuple[int, str]]:
    """Slices to show at each cut: the last ignored and first kept one, or the end slice if uncut."""
    picks = [(start - 1, "ignored"), (start, "kept")] if start > 0 else [(0, "kept, start not cut")]
    picks += [(end - 1, "kept"), (end, "ignored")] if end < n else [(n - 1, "kept, end not cut")]
    return picks


def render_qa(ct: np.ndarray, doc: dict, window: Sequence[float], out_path: Path, case: str = "") -> Path:
    """Area profile with the cut points, and the cross-sections just outside/inside each cut."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis, n = doc["axis"], doc["n_slices"]
    start, end = effective_range(doc, case)
    areas = np.asarray(doc["areas"])
    fig = plt.figure(figsize=(13, 6.4), dpi=80)
    top = fig.add_subplot(2, 1, 1)
    top.plot(areas, color="black", lw=1)
    top.axhline(doc["t"] * doc["ref_start"], color="tab:blue", ls=":", lw=1)
    top.axhline(doc["t"] * doc["ref_end"], color="tab:orange", ls=":", lw=1)
    top.axvspan(0, start, color="grey", alpha=0.35)
    top.axvspan(end, n, color="grey", alpha=0.35)
    flags = f"  CHECK: {', '.join(doc['warn'])}" if doc.get("warn") else ""
    over = "  (manual override)" if doc.get("override") else ""
    top.set_title(f"{case}: kept slices [{start}, {end}) of {n}; grey = ignored{over}{flags}", fontsize=10)
    top.set_xlabel("slice along the log")
    top.set_ylabel("cross-section (voxels)")
    picks = qa_picks(start, end, n)
    lo, hi = window
    for k, (i, where) in enumerate(picks):
        ax = fig.add_subplot(2, 4, 5 + k)
        ax.imshow(np.take(ct, i, axis=axis)[::2, ::2], cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"slice {i} ({where})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def effective_range(doc: dict, case: str = "") -> Tuple[int, int]:
    """The manual override when there is one, else the detected range."""
    src = doc.get("override") or doc
    try:
        start, end = int(src["start"]), int(src["end"])
        n = int(doc["n_slices"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{case}: valid_range.json needs integer start, end and n_slices ({e!r})") from e
    if not 0 <= start < end <= n:
        raise ValueError(f"{case}: invalid valid_range.json range [{start}, {end}) for {n} slices")
    return start, end


def check_shape(doc: dict, shape: Sequence[int], case: str = "") -> None:
    """Refuse a valid_range.json written for a different volume than the labels it is applied to."""
    axis, n = int(doc["axis"]), int(doc["n_slices"])
    if not 0 <= axis < len(shape) or shape[axis] != n:
        raise ValueError(f"{case}: valid_range.json is for {n} slices on axis {axis}, labels are {tuple(shape)}; "
                         "rerun scan-range")


def apply_ignore(labels: np.ndarray, axis: int, start: int, end: int) -> np.ndarray:
    out = labels.copy()
    view = np.moveaxis(out, axis, 0)
    view[:start] = config.IGNORE_LABEL
    view[end:] = config.IGNORE_LABEL
    return out


def outside_fraction(bbox: Sequence[Sequence[int]], axis: int, start: int, end: int) -> float:
    """Share of a component's extent along the log axis that lies outside ``[start, end)``."""
    a, b = int(bbox[axis][0]), int(bbox[axis][1])
    if b <= a:
        return 0.0
    inside = max(0, min(b, end) - max(a, start))
    return 1.0 - inside / (b - a)


def load_doc(case_dir: Path) -> Optional[dict]:
    p = Path(case_dir) / "valid_range.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{Path(case_dir).name}: broken {p}: {e}") from e


def save_doc(case_dir: Path, doc: dict) -> Path:
    """Write *doc*, keeping a manual override already in the file."""
    p = Path(case_dir) / "valid_range.json"
    old = load_doc(case_dir)
    if old and old.get("override"):
        doc = {**doc, "override": old["override"]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p
