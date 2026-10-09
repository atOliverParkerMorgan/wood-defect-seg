"""The chosen bark boundary as a layer volume, and its effect on a labelmap.

Layer codes: OUTSIDE (not log material: air, also air inside the log's envelope, or anything
off the log), WOOD (log material below the bark), BARK. Inside the layer every class becomes
Bark; outside it, old Bark becomes Healthy wood on log material and Background elsewhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.bark import surface
from wood_seg.annotation.bark.pipeline import STEP_MM, BarkResult, _inplane, point_sectors, sector_id, slice_of

OUTSIDE, WOOD, BARK = 0, 1, 2
CHOICES = ("A", "B", "C", "no bark")


def choose(sector_list: List[dict], agent_rows: List[dict], human_docs: List[dict],
           min_conf: float = 0.7) -> Dict[str, str]:
    """Sector id -> chosen candidate or "no bark". The user beats the agent beats candidate A."""
    out = {s["id"]: "A" for s in sector_list}
    for r in agent_rows:
        try:
            conf = float(r.get("confidence", 0) or 0)
        except (TypeError, ValueError):
            conf = 0.0
        if r.get("id") in out and r.get("choice") in CHOICES and conf >= min_conf:
            out[r["id"]] = r["choice"]
    for doc in sorted(human_docs, key=lambda d: str(d.get("exported_at", ""))):
        for sid, choice in (doc.get("sectors") or {}).items():
            if sid in out and choice in CHOICES:
                out[sid] = choice
    return out


def chosen_depths(result: BarkResult, sector_list: List[dict], choices: Dict[str, str]) -> np.ndarray:
    """Per outline point, the depth (mm) of the candidate chosen for its sector; 0 for "no bark"."""
    case = sector_list[0]["case"] if sector_list else ""
    ai, zi = point_sectors(result)
    depth = result.depth["A"].astype(np.float32).copy()
    for a, z in set(zip(ai.tolist(), zi.tolist())):
        choice = choices.get(sector_id(case, a, z), "A")
        sel = (ai == a) & (zi == z)
        depth[sel] = 0.0 if choice == "no bark" else result.depth[choice][sel]
    return depth


def layer_volume(ct: np.ndarray, result: BarkResult, depth: np.ndarray, case: str = "") -> np.ndarray:
    """Layer codes for the whole volume. Slices without a boundary get WOOD / OUTSIDE only."""
    axis = result.axis
    sp = _inplane(result.spacing, axis)
    thr = surface.air_threshold(ct)
    out = np.zeros(ct.shape, dtype=np.uint8)
    rows = {int(z): i for i, z in enumerate(result.slices)}
    for z in range(ct.shape[axis]):
        g = surface.slice_geometry(slice_of(ct, axis, z), thr, sp, step_mm=STEP_MM)
        if g is None:
            continue
        codes = np.where(g.log & g.material, WOOD, OUTSIDE).astype(np.uint8)
        if z in rows:
            part = result.part(rows[z])
            if len(g.outline) != part.stop - part.start:
                raise ValueError(f"{case}: slice {z} no longer matches boundary.npz; rerun `annotate bark`")
            codes[surface.layer_mask(g, depth[part], sp)] = BARK
        slice_of(out, axis, z)[...] = codes
    return out


def apply_layer(labels: np.ndarray, layer: np.ndarray, case: str = "") -> np.ndarray:
    if labels.shape != layer.shape:
        raise ValueError(f"{case}: bark layer {layer.shape} does not match labels {labels.shape}; rerun bark-apply")
    out = labels.copy()
    old = labels == volumes.LABEL_BARK
    out[old & (layer == WOOD)] = volumes.LABEL_WOOD
    out[old & (layer == OUTSIDE)] = volumes.LABEL_BACKGROUND
    out[layer == BARK] = volumes.LABEL_BARK
    return out


def write_gold_v2(label_path: Path, layer: np.ndarray, affine: np.ndarray, out_dir: Path) -> Path:
    """The annotated part's labels with the new bark, written to *out_dir* (the original is untouched)."""
    label_path = Path(label_path)
    lab = volumes.load(label_path, np.uint8).data
    case = label_path.name[: -len(".nii.gz")] if label_path.name.endswith(".nii.gz") else label_path.stem
    return volumes.save_labels(Path(out_dir) / label_path.name, apply_layer(lab, layer, case), affine)
