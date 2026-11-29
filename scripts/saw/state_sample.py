"""A stratified sample of knot states for checking by eye (item 8): python state_sample.py STATE_DIR KNOT_DIR OUT_JSON
REQ_JSON [N_PER_STATE]. Knots of 10 mm and more, N per proposed state (fixed seed), shuffled; REQ_JSON is a render
request for the review service (knot view on the instance volumes of KNOT_DIR, relative to the data repo)."""
import csv
import glob
import json
import random
import sys
from pathlib import Path

if __name__ == "__main__":
    sdir, kdir_rel, out, req = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    pool = {}
    for f in sorted(glob.glob(str(sdir / "DUB_*_state.csv"))):
        case = Path(f).stem.replace("_state", "")
        for r in csv.DictReader(open(f)):
            if float(r["d_max_mm"]) >= 10:
                pool.setdefault(r["state"], []).append({"case": case, **r})
    rng = random.Random(20261129)
    pick = []
    for st, rows in sorted(pool.items()):
        pick += rng.sample(rows, min(n, len(rows)))
    rng.shuffle(pick)
    for i, r in enumerate(pick, 1):
        r["id"] = f"S{i:02d}"
    out.write_text(json.dumps(pick, indent=1))
    items = [{"case": r["case"], "view": "knot", "knot": int(r["knot"]), "inst": kdir_rel, "half_mm": 40,
              "labels_too": True, "name": r["id"]} for r in pick]
    req.write_text(json.dumps({"id": "state_check", "items": items}))
    print({k: len(v) for k, v in pool.items()}, len(pick))
