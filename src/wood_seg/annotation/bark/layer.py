"""The chosen bark boundary as a layer volume, and its effect on a labelmap.

Layer codes: OUTSIDE (not log material: air, also air inside the log's envelope, or anything
off the log), WOOD (log material below the bark), BARK, and UNTOUCHED for slices that had no
boundary (outside the valid range when `annotate bark` ran): labels there are left as they are,
so widening the valid range later never silently strips bark. Inside the layer, insect damage, cracks
and rot keep their label (the user's priority, 2026-10-11: insect > crack > rot > bark) and every other
class becomes Bark. Knots do not win: knot labels inside the layer are mostly the models calling
bright bark "knot" (43 % of DUB_22's knot voxels), except real stubs that continue below the bark (`keep`). Outside the layer, old Bark becomes Healthy wood on
log material and Background elsewhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.bark import surface
from wood_seg.annotation.bark.pipeline import STEP_MM, BarkResult, _inplane, point_sectors, sector_id, slice_of

OUTSIDE, WOOD, BARK, UNTOUCHED = 0, 1, 2, 3
OVER_BARK = (volumes.LABEL_INSECT, volumes.LABEL_CRACK, volumes.LABEL_ROT)   # keep their label inside the layer
CHOICES = ("D", "A", "B", "no bark")
LOG_DEFAULTS = ("D", "A")


def agent_choice(row: dict, min_conf: float = 0.7, rev: Optional[str] = None) -> Optional[str]:
    """The agent's choice if it counts: a known choice, confident enough, made on this boundary."""
    try:
        conf = float(row.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        return None
    if rev is not None and row.get("rev") and row["rev"] != rev:
        return None
    choice = row.get("choice")
    return choice if choice in CHOICES and conf >= min_conf else None


def log_default(human_docs: List[dict], case: str, proposed: str = "D", rev: Optional[str] = None) -> str:
    """The line that applies to a log's sectors unless one is decided: the user's latest choice for
    this revision, otherwise the proposal."""
    out = proposed
    for doc in sorted(human_docs, key=lambda d: str(d.get("exported_at", ""))):
        seen = (doc.get("revs") or {}).get(case)
        if rev is not None and seen and seen != rev:
            continue
        choice = (doc.get("defaults") or {}).get(case)
        if choice in LOG_DEFAULTS:
            out = choice
    return out


def choose(sector_list: List[dict], agent_rows: List[dict], human_docs: List[dict],
           min_conf: float = 0.7, rev: Optional[str] = None, default: str = "D") -> Dict[str, str]:
    """Sector id -> chosen candidate or "no bark". The user beats the agent beats the log's default
    line (*default*, see `log_default`).

    With *rev* (the boundary file's revision), decisions recorded for another revision are ignored:
    a rerun of `annotate bark` changes what the numbered lines and the candidates mean.
    """
    out = {s["id"]: default for s in sector_list}
    case = sector_list[0].get("case", "") if sector_list else ""
    for r in agent_rows:
        choice = agent_choice(r, min_conf, rev)
        if r.get("id") in out and choice is not None:
            out[r["id"]] = choice
    for doc in sorted(human_docs, key=lambda d: str(d.get("exported_at", ""))):
        seen = (doc.get("revs") or {}).get(case)
        stale = rev is not None and seen and seen != rev
        for sid, choice in (doc.get("sectors") or {}).items():
            # "no bark" holds whatever the candidate lines are; a line choice only for its revision
            if sid in out and choice in CHOICES and (not stale or choice == "no bark"):
                out[sid] = choice
    return out


def chosen_depths(result: BarkResult, sector_list: List[dict], choices: Dict[str, str]) -> np.ndarray:
    """Per outline point, the depth (mm) of the candidate chosen for its sector; 0 for "no bark"."""
    case = sector_list[0]["case"] if sector_list else ""
    ai, zi = point_sectors(result)
    depth = result.depth["D"].astype(np.float32).copy()
    for a, z in set(zip(ai.tolist(), zi.tolist())):
        choice = choices.get(sector_id(case, a, z), "D")
        sel = (ai == a) & (zi == z)
        depth[sel] = 0.0 if choice == "no bark" else result.depth[choice][sel]
    return depth


def layer_volume(ct: np.ndarray, result: BarkResult, depth: np.ndarray, case: str = "") -> np.ndarray:
    """Layer codes for the whole volume. Slices without a boundary are UNTOUCHED."""
    axis = result.axis
    sp = _inplane(result.spacing, axis)
    thr = surface.air_threshold(ct)
    out = np.full(ct.shape, UNTOUCHED, dtype=np.uint8)
    for i, z in enumerate(result.slices):
        z = int(z)
        g = surface.slice_geometry(slice_of(ct, axis, z), thr, sp, step_mm=STEP_MM)
        part = result.part(i)
        if g is None or len(g.outline) != part.stop - part.start:
            raise ValueError(f"{case}: slice {z} no longer matches boundary.npz; rerun `annotate bark`")
        codes = np.where(g.log & g.material, WOOD, OUTSIDE).astype(np.uint8)
        codes[surface.layer_mask(g, depth[part], sp)] = BARK
        slice_of(out, axis, z)[...] = codes
    return out


def apply_layer(labels: np.ndarray, layer: np.ndarray, case: str = "",
                keep: Optional[np.ndarray] = None) -> np.ndarray:
    """*keep*: voxels that keep their label inside the layer too (real knot stubs, `knot.near_bark`)."""
    if labels.shape != layer.shape:
        raise ValueError(f"{case}: bark layer {layer.shape} does not match labels {labels.shape}; rerun bark-apply")
    out = labels.copy()
    old = labels == volumes.LABEL_BARK                      # UNTOUCHED voxels match no rule below
    out[old & (layer == WOOD)] = volumes.LABEL_WOOD
    out[old & (layer == OUTSIDE)] = volumes.LABEL_BACKGROUND
    to_bark = (layer == BARK) & ~np.isin(labels, OVER_BARK)
    if keep is not None:
        to_bark &= ~keep
    out[to_bark] = volumes.LABEL_BARK
    return out


def write_gold_v2(label_path: Path, layer: np.ndarray, affine: np.ndarray, out_dir: Path) -> Path:
    """The annotated part's labels with the new bark, written to *out_dir* (the original is untouched).

    A CVAT knot that continues below the bark/wood boundary stays Knot inside the layer (a real stub,
    `knot.near_bark`); CVAT has no knot bands under the bark, so nothing else of the knot changes.
    """
    from wood_seg.annotation import knot

    label_path = Path(label_path)
    vol = volumes.load(label_path, np.uint8)
    lab = vol.data
    case = label_path.name[: -len(".nii.gz")] if label_path.name.endswith(".nii.gz") else label_path.stem
    _, stub, _ = knot.near_bark(lab, layer, volumes.infer_log_axis(lab.shape, vol.zooms), vol.zooms)
    return volumes.save_labels(Path(out_dir) / label_path.name, apply_layer(lab, layer, case, keep=stub), affine)
