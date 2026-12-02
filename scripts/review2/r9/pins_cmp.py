"""Round 9 (2026-12-01): each log's pins.json against its backup before round 9. Pins that were ok and are not now, and pins whose painted
voxels shrank by more than half. python pins_cmp.py (cwd: the data repo)."""
import json
import os
from pathlib import Path
import sys
if not os.environ.get("RUN_HOME"):
    sys.exit("pins_cmp.py: set RUN_HOME (the round's directory under ~, e.g. rv13)")
bk = Path.home() / os.environ["RUN_HOME"] / "final_before"
root = Path("data/annotation/cases")
tot = {"logs": 0, "pins": 0, "lost_ok": 0, "gained_ok": 0, "shrunk": 0, "new": 0}
rows = []
for case in sorted(d for d in os.listdir(root) if (root / d / "meta.json").exists()):
    a_p, b_p = bk / f"{case}.pins.json", root / case / "pins.json"
    if not b_p.exists() or not a_p.exists():
        continue
    a = {r["id"]: r for r in json.loads(a_p.read_text())["pins"]} if a_p.exists() else {}
    b = {r["id"]: r for r in json.loads(b_p.read_text())["pins"]}
    tot["logs"] += 1; tot["pins"] += len(b)
    for i, r in b.items():
        o = a.get(i)
        if o is None:
            tot["new"] += 1; continue
        if o["ok"] and not r["ok"]:
            tot["lost_ok"] += 1; rows.append((case, i, "lost ok", o.get("voxels"), r.get("voxels"), r.get("label"), r.get("rule")))
        elif r["ok"] and not o["ok"]:
            tot["gained_ok"] += 1
        ov, nv = o.get("voxels") or 0, r.get("voxels") or 0
        if ov > 50 and nv < 0.5 * ov:
            tot["shrunk"] += 1; rows.append((case, i, "shrunk", ov, nv, r.get("label"), r.get("rule")))
print(json.dumps(tot))
for x in rows:
    print(*x)
