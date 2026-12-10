"""Re-measure the spot-check knots (7.4, answered 2026-11-29) with the current `knots.measure`/`kind`, on the instance
volumes and labels they were drawn from. Run from the data repo, in a job.

    python spot_eval.py OUT_DIR KEY_JSON

KEY_JSON is the sample's key (knot_spot.py); RELEASE (env) must be the release the instances were built on.
Writes OUT_DIR/spot_eval.json: one row per item with the new measures and kind.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

KDIR = Path(os.environ.get("KDIR", "data/derived/knots/2026-11-20"))
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))

if __name__ == "__main__":
    out = Path(sys.argv[1])
    key = json.loads(Path(sys.argv[2]).read_text())
    by_case = {}
    for r in key:
        by_case.setdefault(r["case"], []).append(r)
    res = []
    for case, items in sorted(by_case.items()):
        lp, _ = paths(case)
        L = volumes.load(lp, np.uint8)
        inst = volumes.load(KDIR / f"{case}.nii.gz").data
        axis = volumes.infer_log_axis(L.data.shape, L.zooms)
        p = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
        ids = [int(r["knot"]) for r in items]
        sub = np.where(np.isin(inst, ids), inst, 0).astype(np.int32)
        rows = {r["knot"]: r for r in knots.measure(L.data, sub, int(max(ids)), p, L.zooms, axis)}
        for r in items:
            new = rows.get(int(r["knot"]), {})
            res.append({"id": r["id"], "case": case, "knot": int(r["knot"]), "old_kind": r["kind"], **new,
                        "shoot": knots.shoot(new) if new else None})
        print(case, len(items), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spot_eval.json").write_text(json.dumps(res, indent=1))
