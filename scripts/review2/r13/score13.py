"""Verdicts against the key: python score13.py BLIND_DIR KEY_DIR verdicts_A.jsonl ... -> table by (label class, model class), list of items where the model's side won."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
N = {0: "bg", 1: "wood", 2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect", 7: "ign"}
B, K = Path(sys.argv[1]), Path(sys.argv[2]); T = defaultdict(Counter); V = defaultdict(Counter); rows = []; tot = Counter()
for f in sys.argv[3:]:
    for ln in open(B / f):
        if not ln.strip(): continue
        d = json.loads(ln); c = d["id"].split("#")[0]
        kf = K / f"{c}_key.json"
        if not kf.exists(): continue
        k = json.loads(kf.read_text())[d["id"]]; it = next(i for i in json.loads((B / c / "items.json").read_text()) if i["id"] == d["id"])
        r = "label" if d["v"] == k["label"] else "model" if d["v"] in "AB" else d["v"]
        p = f"{N[k['was']]}>{N[k['model']]}"; T[p][r] += 1; V[p][r] += it["mm3"]; tot[r, d["c"]] += 1
        rows.append(dict(id=d["id"], r=r, c=d["c"], pair=p, z=it["z"], zr=it["zr"], x=it["x"], y=it["y"], mm3=it["mm3"], ct=it["ct"], wood=it["wood_ct"], why=d["why"], shape=d.get("shape", "")))
print(dict(tot))
for p, c in sorted(T.items(), key=lambda t: -sum(t[1].values())): print(f"{p:14s}", dict(c), {a: round(v / 1000, 1) for a, v in V[p].items()}, "cm3")
print()
for r in sorted(rows, key=lambda r: -r["mm3"]):
    if r["r"] in ("model", "neither"): print(r["r"], r["c"], r["id"], r["pair"], r["mm3"], "mm3 z", r["zr"], r["x"], r["y"], "|", r["why"][:130], "|", r["shape"][:80])
json.dump(rows, open(K / "scored.json", "w"))
