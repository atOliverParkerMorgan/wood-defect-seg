"""Re-run `knot_state.propose` on knot state tables in place from their stored features: python repropose.py
STATE_DIR [CASE...]."""
import csv
import sys
from collections import Counter
from pathlib import Path

from wood_seg.analysis import knot_state as ks

if __name__ == "__main__":
    d = Path(sys.argv[1])
    files = [d / f"{c}_state.csv" for c in sys.argv[2:]] or sorted(d.glob("*_state.csv"))
    tot = Counter()
    for f in files:
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        for r in rows:
            feat = {"void_mm3": float(r["void_mm3"]), "dark_share": float(r["dark_share"]),
                    "dead_from_r_mm": float(r["dead_from_r_mm"]) if r["dead_from_r_mm"] not in ("", "None") else None}
            r["state"] = ks.propose(feat, {k: float(r[k]) for k in ("rot_share", "r_in_mm", "r_out_mm")})
            tot[r["state"]] += 1
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(dict(tot))
