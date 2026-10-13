"""Q5 (the user, 2026-10-11): on dub_37, CVAT's rot on bright branch stubs at the surface and on the
dark band under the bark is not rot. Removed from the gold v2 rot by a rule, kept as separate masks.

Rule: a CVAT rot component (26-connected) of the log's parts whose median depth below the surface is
under ``max_depth_mm`` and whose voxels the held-out models label at least ``min_frac`` bark or
background (the band) or at least ``min_frac`` knot (the stub). Its voxels that no model calls rot get the models' label,
rot/crack/insect read as wood, and then the bark layer's rule. The fix lives in
``data/annotation/gold_rot_fix/<case>.nii.gz`` (the new label, 255 = unchanged) so it can be applied
again whenever the gold v2 labels are rebuilt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
from scipy import ndimage

from wood_seg import config
from wood_seg.annotation import consensus, volumes
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.components import STRUCT26

FIX_ROOT = Path("data/annotation/gold_rot_fix")
UNCHANGED = 255


def components_to_remove(gold: np.ndarray, cons: np.ndarray, zooms, axis: int, max_depth_mm: float = 15.0,
                         min_frac: float = 0.5) -> List[dict]:
    lab, n = ndimage.label(gold == 3, STRUCT26)
    sp = [zooms[a] for a in range(3) if a != axis]
    inplane = [d for d in range(3) if d != axis]
    cache = {}

    def depth(z):
        if z not in cache:
            m = ndimage.binary_fill_holes(slice_of(gold > 0, axis, z))
            cache[z] = ndimage.distance_transform_edt(m, sampling=sp)
        return cache[z]

    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == k
        coords = np.nonzero(m)
        full = [coords[d] + sl[d].start for d in range(3)]
        dep = np.concatenate([depth(int(z))[full[inplane[0]][full[axis] == z], full[inplane[1]][full[axis] == z]]
                              for z in np.unique(full[axis])])
        c = cons[sl][m]
        band = float(np.isin(c, (0, 4)).mean())
        knot = float((c == 2).mean())
        if float(np.median(dep)) < max_depth_mm and (band >= min_frac or knot >= min_frac):
            out.append({"k": k, "bbox": [[s.start, s.stop] for s in sl], "vox": int(m.sum()),
                        "depth_med_mm": round(float(np.median(dep)), 1), "band": round(band, 3), "knot": round(knot, 3),
                        "kind": "band" if band >= min_frac else "stub"})
    return out, lab


def fix_volume(gold: np.ndarray, cons: np.ndarray, layer: np.ndarray, lab: np.ndarray, removed: List[dict],
               case: str, model_rot: np.ndarray = None) -> np.ndarray:
    """Inside a removed piece, voxels a model calls rot (*model_rot*) stay rot: a decayed knot core that
    CVAT outlined too widely keeps its decayed tissue (Q4, Q6)."""
    from wood_seg.annotation.bark.layer import apply_layer

    mask = np.isin(lab, [r["k"] for r in removed])
    if model_rot is not None:
        mask &= ~model_rot
    rep = cons.copy()
    rep[np.isin(rep, (3, 5, 6))] = 1
    rep = apply_layer(rep, layer, case)
    out = np.full(gold.shape, UNCHANGED, np.uint8)
    out[mask] = rep[mask]
    return out


def apply_fix(labels: np.ndarray, fix: np.ndarray) -> np.ndarray:
    out = labels.copy()
    sel = fix != UNCHANGED
    out[sel] = fix[sel]
    return out


def run_case(case: str, voters: List[np.ndarray], cvat_path: Path, gold_path: Path, layer_path: Path,
             out_root: Path = FIX_ROOT, write_gold: bool = True) -> dict:
    """Find the components in the original CVAT labels (*cvat_path*, never written), so a rerun gives the
    same fix; write the fixed labels to *gold_path* (gold v2)."""
    g = volumes.load(cvat_path, np.uint8)
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    layer = volumes.load(layer_path, np.uint8).data
    axis = volumes.infer_log_axis(g.data.shape, g.zooms)
    removed, lab = components_to_remove(g.data, cons, g.zooms, axis)
    model_rot = np.zeros(g.data.shape, bool)
    for v in voters:
        model_rot |= v == 3
    fix = fix_volume(g.data, cons, layer, lab, removed, case, model_rot)
    volumes.save_labels(Path(out_root) / f"{case}.nii.gz", fix, g.affine)
    vox = float(np.prod(g.zooms))
    doc = {"case": case, "removed": removed, "removed_mm3": round(float((fix != UNCHANGED).sum()) * vox, 1),
           "gold_rot_mm3_before": round(float((g.data == 3).sum() * vox), 1)}
    (Path(out_root) / f"{case}.json").write_text(json.dumps(doc, indent=1))
    if write_gold:                      # gold v2 = CVAT + the bark layer (bark-apply), then this fix
        from wood_seg.annotation.bark.layer import apply_layer

        volumes.save_labels(gold_path, apply_fix(apply_layer(g.data, layer, case), fix), g.affine)
    return doc
