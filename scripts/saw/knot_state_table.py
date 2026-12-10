"""Sound / dead per knot (item 8): `knot_state.features` and the proposal for each knot of KNOT_DIR/<case>.csv (kind
knot, and traces with a shoot). Run from the data repo, in a job.

    python knot_state_table.py OUT_DIR CASE...

KNOT_DIR (default data/derived/knots/<release>) holds the instance volumes and tables; IDS="DUB_13:19+DUB_23:3" (+, since sbatch --export splits commas) limits
the run to those knots. Writes OUT_DIR/<case>_state.csv.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import knot_state as ks  # noqa: E402
from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
PAD_MM = 8.0
COLS = ["knot", "kind", "state", "dead_from_r_mm", "void_mm3", "void_share", "dark_share", "knot_minus_wood_hu",
        "rot_share", "r_in_mm", "r_out_mm", "d_max_mm"]


def one(case: str, out: Path) -> list:
    kdir = Path(os.environ.get("KNOT_DIR", f"data/derived/knots/{_release().name.replace('final_labels_', '')}"))
    ids_env = os.environ.get("IDS")
    want = None
    if ids_env:
        want = {int(x.split(":")[1]) for x in ids_env.replace("+", ",").split(",") if x.split(":")[0] == case}
        if not want:
            return []
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L, zooms = lab.data, lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    ct = volumes.load(cp).data
    inst = volumes.load(kdir / f"{case}.nii.gz").data
    pith = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
    rows = {int(r["knot"]): r for r in csv.DictReader(open(kdir / f"{case}.csv"))}
    objs = ndi.find_objects(inst)
    pad = [int(np.ceil(PAD_MM / z)) for z in zooms]
    res = []
    for k, sl in enumerate(objs, 1):
        r = rows.get(k)
        if sl is None or r is None or (want is not None and k not in want):
            continue
        if want is None and not (r["kind"] == "knot" or str(r.get("shoot")) in ("True", "true")):
            continue
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, inst.shape[a])) for a, (s, p) in enumerate(zip(sl, pad)))
        m = np.asarray(inst[box]) == k
        idx = np.argwhere(np.ones(m.shape, bool)) + np.array([b.start for b in box])
        rr, _, _ = knots._frame(inst.shape, axis, pith, zooms, idx)
        f = ks.features(m, np.asarray(ct[box]), np.asarray(L[box]), rr.reshape(m.shape), zooms, axis=axis)
        state = ks.propose(f, {k2: float(r[k2]) for k2 in ("rot_share", "r_in_mm", "r_out_mm")})
        res.append({"knot": k, "kind": r["kind"], "state": state, **f, "rot_share": r["rot_share"],
                    "r_in_mm": r["r_in_mm"], "r_out_mm": r["r_out_mm"], "d_max_mm": r["d_max_mm"]})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{case}_state.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    from collections import Counter
    print(case, len(res), dict(Counter(x["state"] for x in res)), flush=True)
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
