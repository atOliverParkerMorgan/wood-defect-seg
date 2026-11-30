"""7.5: model against labels, knot by knot (docs/specs/VALUE_7_12.md). Run from the data repo, in a job.

    python knot_match.py OUT_DIR CASE...

For each gold part: knot instances (`knot_instances.instance_table`) on the gold labels (GOLD) and on a model's
prediction (PRED_DIR/<case>.nii.gz, e.g. the held-out fold 5 validation output of Dataset012, or Dataset015's
out-of-fold validation output, which is resampled along the log and is copied back onto the label grid), both on the
same pith line (PITH_DIR); `knots.match` of the reference knots (kind knot, all and >= 10 mm) by the predicted ones. Writes
OUT_DIR/<case>.json and, with the last case, nothing else (the summary is a separate step).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knot_instances import instance_table  # noqa: E402
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

PRED = Path(os.environ["PRED_DIR"])
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    ref = volumes.load(lp, np.uint8)
    pred = volumes.load(PRED / f"{case}.nii.gz", np.uint8)
    zooms = ref.zooms
    R = ref.data
    regrid = pred.data.shape != R.shape or not np.allclose(pred.affine, ref.affine, atol=1e-3)
    outside = {}
    if regrid:
        P, cover = volumes.to_grid(pred.data, pred.affine, R.shape, ref.affine)
        outside = {"label_vox": int((~cover & (R > 0)).sum()), "knot_vox": int((~cover & (R == 2)).sum()),
                   "knot_cm3": round(float((~cover & (R == 2)).sum()) * float(np.prod(zooms)) / 1000, 3)}
        R = np.where(cover, R, 0).astype(np.uint8)              # compare where both exist
        del cover
    else:
        P = pred.data
    axis = volumes.infer_log_axis(ref.data.shape, zooms)
    p = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
    ri, _, rrows, _, _, _ = instance_table(R, p, zooms, axis)
    pi, _, prows, _, _, _ = instance_table(P, p, zooms, axis)
    doc = {"case": case, "pred_dir": str(PRED), "pred_regridded": bool(regrid),
           "ref_outside_pred": outside}
    for name, keep in (("knot_all", lambda r: r["kind"] == "knot"),
                       ("knot_ge10", lambda r: r["kind"] == "knot" and r["d_max_mm"] >= 10)):
        sel = [r for r in rrows if keep(r)]
        ids = np.array([r["knot"] for r in sel], int)
        ref_sel = np.where(np.isin(ri, ids), ri, 0)
        m = knots.match(ref_sel, sel, pi, prows)
        m["pairs"] = None
        doc[name] = m
    doc["pred_kinds"] = {k: sum(r["kind"] == k for r in prows) for k in ("knot", "trace", "speck", "edge")}
    doc["ref_kinds"] = {k: sum(r["kind"] == k for r in rrows) for k in ("knot", "trace", "speck", "edge")}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1, default=float))
    print(case, json.dumps({k: {kk: doc[k][kk] for kk in ("ref", "pred", "matched", "recall")}
                            for k in ("knot_all", "knot_ge10")}), flush=True)
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
