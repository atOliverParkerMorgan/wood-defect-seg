"""Inventory of the 31 case folders: status files per step, final class volumes (light: JSON only)."""
import json, os, sys, time
from pathlib import Path

root = Path("data/annotation/cases")
out = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "logs": {}}
for d in sorted(p for p in root.iterdir() if (p / "meta.json").exists()):
    row = {}
    for step in ("bark", "rot", "knot", "crack"):
        st = d / step / "status.json"
        row[step] = json.loads(st.read_text()) if st.exists() else None
        row[step + "_files"] = sorted(x.name for x in (d / step).iterdir() if not x.name.endswith(".png"))[:30] if (d / step).is_dir() else []
    ka = d / "knot" / "applied.json"
    row["knot_applied"] = json.loads(ka.read_text()) if ka.exists() else None
    prov = d / "final" / "provenance.json"
    if prov.exists():
        row["volumes_mm3"] = json.loads(prov.read_text())["class_volume_mm3"]
        row["final_mtime"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((d / "final" / f"{d.name}.nii.gz").stat().st_mtime))
    meta = json.loads((d / "meta.json").read_text())
    row["meta_keys"] = sorted(meta)
    row["wood_stats"] = meta.get("wood")
    row["raw_voters"] = meta.get("raw_voters")
    out["logs"][d.name] = row
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, r in out["logs"].items():
    v = r.get("volumes_mm3", {})
    print(k, r.get("final_mtime"), "bark" if r["bark"] else "-", "rot:" + str((r["rot"] or {}).get("state", (r["rot"] or {}).get("applied", "-")) if r["rot"] else "rot:-"),
          "knot:" + ("applied" if r["knot_applied"] else ("st" if r["knot"] else "-")), "crack:" + (str(r["crack"]) if r["crack"] else "-"),
          "ins=%.0f" % v.get("Insect damage", v.get("insect", -1)), "wood=%s" % (r["wood_stats"]))
