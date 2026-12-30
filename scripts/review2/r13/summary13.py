"""Table of audit13.py results over the logs. python summary13.py DIR"""
import glob, json, sys
from collections import Counter, defaultdict
R = sorted((json.load(open(f)) for f in glob.glob(sys.argv[1] + "/DUB_*.json")), key=lambda r: int(r["case"][4:]))
T, N, z = defaultdict(float), Counter(), Counter()
print(len(R), "logs\ncase    runs z x y | steps | no-gap crack n,mm3 insect n,mm3 | air in wood mm3 | specks knot rot crack insect | held-out n")
for r in R:
    p = r["physics"]; g = lambda k: tuple(p.get(k, {"n": 0, "mm3": 0}).values())
    print(f"{r['case']:7s}", *(r["runs"][a]["total"] for a in "zxy"), "|", len(r["steps"]), "|", *g("crack_no_gap"), *g("insect_no_gap"),
          "|", round(p["air_in_wood_mm3"]), "|", *(p.get(k + "_specks", 0) for k in ("knot", "rot", "crack", "insect")), "|", r["n_disagree"])
    for d in r["disagree"]:
        T[d["label"], d["model"]] += d["mm3"]; N[d["label"], d["model"]] += 1
    z.update({k: v for k, v in r["runs"]["z"].items() if k != "total"})
print("held-out (label, model): cm3, pieces (top 120 per log)")
for k, v in sorted(T.items(), key=lambda t: -t[1])[:28]: print("  ", *k, round(v / 1000, 1), N[k])
print("z runs", z.most_common(16))
