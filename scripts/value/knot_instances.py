"""7.3: the knot instance volume and table per log (docs/specs/VALUE_7_12.md). Run from the data repo, in a job.

    python knot_instances.py OUT_DIR PITH_DIR CASE...

Per case, next to (never in) the 8-class labels:
  OUT_DIR/<case>.nii.gz   int32, 0 = no knot, else the knot id (the Knot label split into knots, merged fragments
                          share an id)
  OUT_DIR/<case>.csv      one row per knot: `knots.measure` columns, kind, pieces (fragments merged into it), pith_ok
  OUT_DIR/<case>.json     summary, merge pairs, the pith source and the revision (sha1 of the instance volume: later
                          decisions per knot, such as sound/dead clicks, bind to it)
The pith line and pith_ok come from PITH_DIR (`pith_check.py`) as chosen by `pith_check.pith_choice` (the eye-check
ruling in configs/rulings/pith.json, else the first line and the automatic check); without them the line is computed
here (and pith_ok is null).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.analysis.pith import pith_line, refine_line  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

COLS = ["knot", "kind", "shoot", "steep", "pieces", "volume_cm3", "azimuth_deg", "z_insert_mm", "inclination_deg",
        "r_in_mm", "r_out_mm", "length_mm", "axis_length_mm", "d_max_mm", "d_out_mm", "minor_mm", "w_med_mm",
        "w_inner_mm", "w_outer_mm", "lobe_bins", "lobes_max", "depth_max_mm", "reaches_surface", "rot_share",
        "z_in_mm", "z_out_mm", "az_in_deg", "az_out_deg", "pith_ok"]


def pith_for(case, pdir: Path, ct, L, zooms, axis):
    """The pith line (`pith_check.pith_choice`: the ruled or first line) and its source; computed here without one."""
    ch = pith_choice(case, pdir)
    if ch["npz"].exists():
        return np.load(ch["npz"])["line"].astype(float), ch
    voted = pith_line(ct, L, zooms, axis)
    return refine_line(ct, L, zooms, axis, voted)[0], {"line": "refined here", "pith_ok": None, "pith_ok_from": None,
                                                        "pith_ok_auto": None}


def instance_table(L: np.ndarray, p: np.ndarray, zooms, axis: int):
    """The knot instance pipeline on any 8-class map (labels or a model's prediction): split at the pith core, split
    merged knots, join fragments, measure, kind. Returns (instance volume int32, n, rows, pairs, n_pieces, n_split)."""
    inst0, n0 = knots.instances(L, p, zooms, axis)
    d_out = knots.depth_below_bark(L, zooms, axis)
    d_bark = knots.distance_to_bark(L, zooms)
    rows0 = knots.measure(L, inst0, n0, p, zooms, axis, d_out, d_bark)
    inst1, n1, origin = knots.split_merged(inst0, rows0, zooms, axis)
    n_split = n1 - n0
    del inst0
    rows1 = knots.measure(L, inst1, n1, p, zooms, axis, d_out, d_bark) if n_split else rows0
    pairs = knots.merge_candidates(rows1) + knots.touching_pairs(inst1, rows1, zooms)
    pairs = [(a, b, g) for a, b, g in pairs if n_split == 0 or origin.get(a) != origin.get(b)]
    inst, n, groups = knots.merge(inst1, pairs)
    del inst1
    rows = knots.measure(L, inst, n, p, zooms, axis, d_out, d_bark)
    for r in rows:
        r["pieces"] = len(groups.get(r["knot"], [r["knot"]]))
        r["shoot"] = knots.shoot(r)
    return inst.astype(np.int32), n, rows, pairs, n0, n_split


def one(case: str, out: Path, pdir: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L = lab.data
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    p, ch = pith_for(case, pdir, ct, L, zooms, axis)
    ok = ch["pith_ok"]
    inst, n, rows, pairs, n0, n_split = instance_table(L, p, zooms, axis)
    for r in rows:
        r["pith_ok"] = ok
    out.mkdir(parents=True, exist_ok=True)
    inst = inst.astype(np.int32)
    rev = hashlib.sha1(np.ascontiguousarray(inst).tobytes()).hexdigest()[:12]
    nib.save(nib.Nifti1Image(inst, lab.affine), str(out / f"{case}.nii.gz"))
    with open(out / f"{case}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    length_m = L.shape[axis] * zooms[axis] / 1000
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("knot", "trace", "speck", "edge")}
    doc = {"case": case, "labels": str(lp), "revision": rev, "pith": ch["line"], "pith_ok": ok,
           "pith_ok_from": ch["pith_ok_from"], "pith_ok_auto": ch["pith_ok_auto"], "n_pieces": n0, "n_split": n_split, "n": n,
           "kinds": kinds, "length_m": round(length_m, 3),
           "merged": [[int(a), int(b), g] for a, b, g in pairs],
           "traces_with_shoot": sum(bool(r["shoot"]) for r in rows),
           "per_m": {"all": round(n / length_m, 1),
                     "knot_d_ge_10": round(sum(r["kind"] == "knot" and r["d_max_mm"] >= 10 for r in rows)
                                           / length_m, 1)}}
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(case, {k: doc[k] for k in ("n_pieces", "n", "kinds", "pith_ok", "revision")}, flush=True)
    return doc


if __name__ == "__main__":
    out, pdir = Path(sys.argv[1]), Path(sys.argv[2])
    print("labels:", _release(), flush=True)
    for c in sys.argv[3:]:
        one(c, out, pdir)
