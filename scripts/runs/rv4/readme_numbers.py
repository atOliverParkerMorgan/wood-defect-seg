"""The README's numbers for the 2026-10-29 release: python readme_numbers.py CHANGES.json (run in ~/wood-defect-seg).
Light: reads the change table and each log's background.json / meta.json."""
import json, sys
from pathlib import Path
import math
ch = json.load(open(sys.argv[1]))
logs = {k: v for k, v in ch.items() if k.startswith("DUB_")}
gold = {k: v for k, v in ch.items() if not k.startswith("DUB_")}
g = lambda d, k: d.get(k, 0.0)
print("CHANGED logs cm3", round(sum(sum(v.values()) for v in logs.values()), 1), " gold", round(sum(sum(v.values()) for v in gold.values()), 1))
print("net wood->bark per log (1>4 - 4>1), top:")
net = {c: g(v, "1>4") - g(v, "4>1") for c, v in logs.items()}
for c, n in sorted(net.items(), key=lambda t: -t[1])[:9]: print("  ", c, round(n))
print("net bark->wood, stripe logs:", {c: round(-net[c]) for c in ("DUB_2", "DUB_35", "DUB_39", "DUB_29")})
print("Background->wood", round(sum(g(v, "0>1") for v in logs.values())), "->bark", round(sum(g(v, "0>4") for v in logs.values())),
      {c: round(g(logs[c], "0>1") + g(logs[c], "0>4")) for c in ("DUB_4", "DUB_16")})
ins = sum(g(v, f"{i}>6") for v in logs.values() for i in range(8) if i != 6) - sum(g(v, f"6>{i}") for v in logs.values() for i in range(8) if i != 6)
print("insect net cm3 over logs", round(ins, 1))
bub, spl = 0.0, {}
for c in sorted(logs):
    d = Path("data/annotation/cases") / c
    st = json.load(open(d / "background.json"))["stats"]
    z = json.load(open(d / "meta.json"))["zooms"]
    v = float(math.prod(z)) / 1000
    bub += st.get("air_in_bark", 0) * v
    if st.get("split_piece_restored"): spl[c] = round(st["split_piece_restored"] * v, 2)
print("air in bark cm3", round(bub, 1), "split restored cm3", spl)
print("gold:", {k: round(sum(g(v, k) for v in gold.values())) for k in ("1>4", "4>1", "0>4", "0>1", "4>0", "1>0")})
