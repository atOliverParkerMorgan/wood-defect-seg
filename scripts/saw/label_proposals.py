"""Proposed label fixes from the sawmill work, written next to the release (never into it): python label_proposals.py
OUT_DIR CASE... (KNOT_DIR, ANATOMY_DIR as for the other scripts).

Per log, OUT_DIR/<case>.nii.gz is the release's 8-class map with two changes, and OUT_DIR/<case>.json counts them:
  1. Insect components whose largest cross-section is crack-shaped (scripts/saw/insect_shapes.py) and that lie at least
     DEEP_MM under the bark (median) -> Crack. On the stored logs these are drying checks (12 of 12 checked by eye,
     2026-11-29); crack-shaped components at the cambium (the gap under lifting bark, some tunnels) stay Insect.
  2. Knot pieces of kind `edge` (within knots.EDGE_MM of the bark layer: the wet inner bark's band, bright specks in
     the bark) -> Wood, or Bark where the anatomy layer says outer bark.
The user decides whether a release takes them (docs/specs/SAWMILL_LAYERS.md, decisions 1 and 3).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from insect_shapes import CRACK_ELONG, CRACK_LEN_MM, CRACK_SKEL_MM, CRACK_THICK_MM, section_shape, skeleton_shape  # noqa
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

KDIR = Path(os.environ.get("KNOT_DIR", "data/derived/knots/2026-11-26"))
ANAT = Path(os.environ.get("ANATOMY_DIR", "data/derived/anatomy/2026-11-26"))
MIN_MM3 = 20.0
DEEP_MM = 3.0
WOOD, KNOT, BARK, CRACK, INSECT = 1, 2, 4, 5, 6


def one(case: str, out: Path) -> dict:
    lab = volumes.load(paths(case)[0], np.uint8)
    L, zooms = lab.data, lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    vox = float(np.prod(zooms))
    P = np.array(L, copy=True)
    doc = {"case": case, "release": str(_release()), "insect_to_crack": {"components": 0, "cm3": 0.0},
           "edge_knot_to_wood": {"pieces": 0, "cm3": 0.0}, "edge_knot_to_bark": {"cm3": 0.0}}
    # 1. crack-shaped Insect under the bark -> Crack
    ins = L == INSECT
    if ins.any():
        comp, n = ndi.label(ins, np.ones((3, 3, 3), bool))
        depth = knots.depth_below_bark(L, zooms, axis)
        for i, sl in enumerate(ndi.find_objects(comp), 1):
            m = comp[sl] == i
            if m.sum() * vox < MIN_MM3:
                continue
            per = m.sum(axis=tuple(a for a in range(3) if a != axis))
            idx = [slice(None)] * 3
            idx[axis] = int(np.argmax(per))
            length, width = section_shape(m[tuple(idx)], sp)
            skel, thick = skeleton_shape(m[tuple(idx)], sp)
            crack = (length >= CRACK_LEN_MM and length >= CRACK_ELONG * width) or (skel >= CRACK_SKEL_MM and
                                                                                   thick <= CRACK_THICK_MM)
            if crack and float(np.median(depth[sl][m])) >= DEEP_MM:
                P[sl][m] = CRACK
                doc["insect_to_crack"]["components"] += 1
                doc["insect_to_crack"]["cm3"] += float(m.sum()) * vox / 1000
        del comp, depth
    # 2. edge knot pieces -> Wood (Bark where the anatomy layer says outer bark)
    rows = list(csv.DictReader(open(KDIR / f"{case}.csv"))) if (KDIR / f"{case}.csv").exists() else []
    edge = [int(r["knot"]) for r in rows if r["kind"] == "edge"]
    if edge:
        inst = volumes.load(KDIR / f"{case}.nii.gz").data
        A = volumes.load(ANAT / f"{case}.nii.gz", np.uint8).data if (ANAT / f"{case}.nii.gz").exists() else None
        objs = ndi.find_objects(inst)
        for k in edge:
            sl = objs[k - 1]
            if sl is None:
                continue
            m = (inst[sl] == k) & (L[sl] == KNOT)
            to_bark = m & (A[sl] == 4) if A is not None else np.zeros_like(m)
            P[sl][m & ~to_bark] = WOOD
            P[sl][to_bark] = BARK
            doc["edge_knot_to_wood"]["pieces"] += 1
            doc["edge_knot_to_wood"]["cm3"] += float((m & ~to_bark).sum()) * vox / 1000
            doc["edge_knot_to_bark"]["cm3"] += float(to_bark.sum()) * vox / 1000
    for k in ("insect_to_crack", "edge_knot_to_wood", "edge_knot_to_bark"):
        doc[k]["cm3"] = round(doc[k]["cm3"], 2)
    doc["voxels_changed"] = int((P != L).sum())
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(P, lab.affine), str(out / f"{case}.nii.gz"))
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc), flush=True)
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
