"""Recompute `depth_max_mm` of a knot table with the current `knots.depth_below_bark` (the log's closed outline) and
re-kind it, without rebuilding the instances: python redepth.py KNOT_DIR CASE... Prints the kinds that changed."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

NUM = ("volume_cm3", "inclination_deg", "axis_length_mm", "d_max_mm", "w_med_mm", "w_inner_mm", "w_outer_mm",
       "depth_max_mm", "r_in_mm", "r_out_mm")

if __name__ == "__main__":
    kdir = Path(sys.argv[1])
    for c in sys.argv[2:]:
        lab = volumes.load(paths(c)[0], np.uint8)
        axis = volumes.infer_log_axis(lab.data.shape, lab.zooms)
        inst = volumes.load(kdir / f"{c}.nii.gz").data
        d = knots.depth_below_bark(lab.data, lab.zooms, axis)
        n = int(inst.max())
        deep = ndi.maximum(d, inst, index=np.arange(1, n + 1)) if n else []
        f = kdir / f"{c}.csv"
        rows = list(csv.DictReader(open(f)))
        cols = list(rows[0].keys()) if rows else []
        changed = []
        for r in rows:
            k = int(r["knot"])
            r["depth_max_mm"] = round(float(deep[k - 1]), 1)
            v = {key: float(r[key]) for key in NUM if r.get(key) not in (None, "")}
            new = knots.kind(v)
            if new != r["kind"]:
                changed.append((k, r["kind"], new))
            r["kind"] = new
            r["shoot"] = knots.shoot(v)
        if rows:
            with open(f, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            j = kdir / f"{c}.json"
            doc = json.loads(j.read_text())
            doc["kinds"] = {k: sum(r["kind"] == k for r in rows) for k in ("knot", "trace", "speck", "edge")}
            doc["traces_with_shoot"] = sum(r["shoot"] for r in rows)
            j.write_text(json.dumps(doc, indent=1))
        print(c, "changed", changed, flush=True)
