"""The README numbers of round 9 from the per-log diffs (~/rv12/qa/<log>.diff.json, rv12_apply.py) and the pins.json of
every log. Standard library only (runs on the login node). python3 numbers.py      (cwd: the data repo)"""
import json
import os
from collections import Counter
from pathlib import Path

QA = Path.home() / os.environ.get("RUN_HOME", "rv12") / "qa"
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]
tot, per = Counter(), {}
for f in sorted(QA.glob("*.diff.json")):
    d = json.loads(f.read_text())
    per[d["case"]] = d["changed_cm3"]
    for k, v in d["changes_cm3"].items():
        tot[k] += v
print("logs with a diff:", len(per), " changed in total: %.1f cm3" % sum(per.values()))
for c, v in sorted(per.items(), key=lambda t: -t[1]):
    if v >= 0.01:
        print("  %-7s %8.3f cm3" % (c, v))
print("by transition (>= 0.01 cm3):")
for k, v in sorted(tot.items(), key=lambda t: -t[1]):
    if v >= 0.01:
        a, b = (int(x) for x in k.split("->"))
        print("  %-14s -> %-14s %8.3f" % (NAMES[a], NAMES[b], v))
r = "data/annotation/cases"
n = ok = 0
for c in sorted(os.listdir(r)):
    p = Path(r) / c / "pins.json"
    if p.exists():
        recs = json.loads(p.read_text())["pins"]
        n += len(recs)
        ok += sum(x["ok"] for x in recs)
print("pins: %d of %d records hold (%.1f %%)" % (ok, n, 100.0 * ok / max(n, 1)))
