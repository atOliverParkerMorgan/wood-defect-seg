"""Recompute `kind` and `shoot` of knot tables in place with the current `knots.kind`/`knots.shoot` (a rule change
needs no rebuild of the instances): python rekind.py KNOT_DIR [CASE...]. Updates <case>.csv and the kinds in
<case>.json; the instance volume and its revision do not change."""
import csv
import json
import sys
from pathlib import Path

from wood_seg.analysis import knots

NUM = ("volume_cm3", "inclination_deg", "axis_length_mm", "d_max_mm", "w_med_mm", "w_inner_mm", "w_outer_mm",
       "depth_max_mm", "r_in_mm", "r_out_mm")

if __name__ == "__main__":
    d = Path(sys.argv[1])
    cases = sys.argv[2:] or sorted(p.stem for p in d.glob("*.csv"))
    for c in cases:
        f = d / f"{c}.csv"
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        cols = list(rows[0].keys())
        before = {r["knot"]: r["kind"] for r in rows}
        for r in rows:
            v = {k: float(r[k]) for k in NUM if r.get(k) not in (None, "")}
            r["kind"] = knots.kind(v)
            r["shoot"] = knots.shoot(v)
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        j = d / f"{c}.json"
        if j.exists():
            doc = json.loads(j.read_text())
            doc["kinds"] = {k: sum(r["kind"] == k for r in rows) for k in ("knot", "trace", "speck", "edge")}
            doc["traces_with_shoot"] = sum(r["shoot"] for r in rows)
            j.write_text(json.dumps(doc, indent=1))
        changed = sum(before[r["knot"]] != r["kind"] for r in rows)
        print(c, "changed", changed, doc["kinds"] if j.exists() else "", flush=True)
