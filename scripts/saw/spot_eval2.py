"""The spot-check knots (7.4) through `knots.split_merged` and `knots.touching_pairs` on the instance volumes they were
drawn from. Run from the data repo, in a job (RELEASE = the release the instances were built on).

    python spot_eval2.py OUT_DIR KEY_JSON

OUT_DIR/spot_eval2.json: per item, the parts it splits into and the pieces it would join; OUT_DIR/<case>.nii.gz: the
sample knots and their neighbours after the split (ids renumbered; origin in the JSON), for rendering.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

KDIR = Path(os.environ.get("KDIR", "data/derived/knots/2026-11-20"))
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    key = json.loads(Path(sys.argv[2]).read_text())
    by_case = {}
    for r in key:
        by_case.setdefault(r["case"], []).append(r)
    res = []
    for case, items in sorted(by_case.items()):
        lp, _ = paths(case)
        L = volumes.load(lp, np.uint8)
        V = volumes.load(KDIR / f"{case}.nii.gz")
        inst = V.data
        axis = volumes.infer_log_axis(L.data.shape, L.zooms)
        p = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
        S = [int(r["knot"]) for r in items]
        objs = ndi.find_objects(inst)
        near = set(S)
        for s in S:
            box = tuple(slice(max(b.start - 6, 0), b.stop + 6) for b in objs[s - 1])
            d = ndi.distance_transform_edt(inst[box] != s, sampling=L.zooms)
            near |= {int(v) for v in np.unique(inst[box][(d <= knots.TOUCH_MM) & (inst[box] > 0)])}
        sub = np.where(np.isin(inst, list(near)), inst, 0).astype(np.int32)
        rows = knots.measure(L.data, sub, int(sub.max()), p, L.zooms, axis)
        pairs = knots.touching_pairs(sub, rows, L.zooms)
        split, n, origin = knots.split_merged(sub, [r for r in rows if r["knot"] in S], L.zooms)
        nib.save(nib.Nifti1Image(split.astype(np.int32), V.affine), str(out / f"{case}.nii.gz"))
        for r in items:
            k = int(r["knot"])
            parts = sorted(i for i, o in origin.items() if o == k)
            joins = [b if a == k else a for a, b, g in pairs if k in (a, b)]
            res.append({"id": r["id"], "case": case, "knot": k, "parts": parts, "joins": joins})
        print(case, [(x["id"], len(x["parts"]), x["joins"]) for x in res if x["case"] == case], flush=True)
    (out / "spot_eval2.json").write_text(json.dumps(res, indent=1))
