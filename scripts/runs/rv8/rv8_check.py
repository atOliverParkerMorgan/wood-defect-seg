"""Round 6 checks per log (cwd: data repo): the drawings of each release that hold before (2026-11-14 state, ~/rv8/final_before)
and after; the new rules' counts; the change table. python rv8_check.py CASE ..."""
import json, sys
from pathlib import Path
H = Path.home() / "rv8"
rel = {p["id"]: p.get("release") for p in json.load(open("data/annotation/human_review2/pins_2026-11-17.json"))["pins"]}

def holds(path):
    if not path.exists():
        return {}
    out = {}
    for r in json.loads(path.read_text())["pins"]:
        pid = r.get("fill_of") or r.get("stroke_of") or r["id"].split("#")[0]
        R = rel.get(pid, "?")
        a = out.setdefault(R, [0, 0])
        a[0] += bool(r["ok"]); a[1] += 1
    return out

for case in sys.argv[1:]:
    d = Path("data/annotation/cases") / case
    b, a = holds(H / "final_before" / f"{case}.pins.json"), holds(d / "pins.json")
    print(f"== {case}")
    for R in sorted(set(a) | set(b), key=str):
        print(f"   pins of release {R}: hold before {b.get(R, ['-', '-'])[0]}/{b.get(R, ['-', '-'])[1]}  after {a.get(R, ['-', '-'])[0]}/{a.get(R, ['-', '-'])[1]}")
    st = json.loads((d / "background.json").read_text())["stats"]
    v = st.get("voids", {})
    print("   voids:", {k: v.get(k) for k in ("pocket", "pocket_insect", "pocket_crack", "pocket_rot", "pocket_gap", "gallery", "walled", "hole", "gallery_cut", "gallery_crack") if v.get(k)})
    print("   reconcile crack_to_rot:", st.get("reconcile", {}).get("crack_to_rot"))
    rf = d / "bark" / "refine.json"
    if rf.exists():
        r6 = json.loads(rf.read_text())
        print("   bark refine:", {k: r6.get(k) for k in ("to_bark", "to_wood", "bark_cm3_before", "bark_cm3_after")}, "steps", {k: v for k, v in r6.get("steps", {}).items() if v})
    k = d / "knot" / "applied.json"
    if k.exists():
        print("   knot:", {x: y for x, y in json.loads(k.read_text())["stats"].items() if x in ("band", "speck", "small_kept")})
    grown = [r for r in json.loads((d / "pins.json").read_text())["pins"] if r.get("grown")] if (d / "pins.json").exists() else []
    print("   knot grown by pins:", [(r["id"][-12:], r["grown"]) for r in grown])
    q = H / "qa" / f"{case}.diff.json"
    if q.exists():
        dd = json.loads(q.read_text())
        big = sorted(dd["changes_cm3"].items(), key=lambda kv: -kv[1])[:8]
        print(f"   changed {dd['changed_cm3']} cm3:", big)
