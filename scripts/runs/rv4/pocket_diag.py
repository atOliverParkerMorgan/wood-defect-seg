"""Every pocket the split would make on a log (from the 2026-10-27 release labels, inside = the filled material per
slice), with its numbers, and whether one of the user's insect pins (both rounds) sits on it.
python pocket_diag.py OUT.json CASE"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from wood_seg.annotation import pins as pm, voids, background

case = sys.argv[2]
REL = Path("data/release/final_labels_2026-10-27/logs")
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
zo = [float(v) for v in meta["zooms"]]
ct = np.asanyarray(nib.load(meta["ct"]).dataobj).astype(np.float32)
lab = np.asanyarray(nib.load(str(REL / f"{case}.nii.gz")).dataobj).astype(np.uint8)
inside = background.log_masks(ct, 2, zo)[0]
thr = float(background.air_threshold(ct)); air = voids.air_level(ct, inside)
clear = (air + thr) / 2
S26 = np.ones((3, 3, 3), bool)
L, n = ndi.label(inside & (lab == 0), S26)
sizes = np.bincount(L.ravel(), minlength=n + 1)
objs = ndi.find_objects(L)
pins = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"]
        if p["case"] == case and p.get("target") == "Insect damage" and p.get("view") == "x"]
pts = []
for p in pins:
    for t in (pm.parts(p) or [{"pts": [[p["x"], p["y"]]], "fill": False}]):
        xs, ys = pm.area(t["pts"]) if t.get("fill") else (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
        pts += [(int(x), int(y), int(p["z"]), p["id"]) for x, y in zip(xs, ys)]
inplane = np.ones((3, 3, 1), bool)
rows = []
for i in np.flatnonzero(sizes[1:] >= 30) + 1:
    o = objs[i - 1]; comp = L[o] == i; C = ct[o]
    deep = air + 0.25 * (thr - air)
    cl, k = ndi.label(comp & (C <= deep), S26)
    if not k: continue
    cs = np.bincount(cl.ravel(), minlength=k + 1); cs[0] = 0
    core = cs[cl] >= 3
    pockets = ndi.binary_dilation(core, inplane) & comp
    sub, m = ndi.label(pockets, S26)
    for j, so in enumerate(ndi.find_objects(sub), start=1):
        if so is None: continue
        s = sub[so] == j; v = C[so][s]
        ext = [(so[a].stop - so[a].start) * zo[a] for a in range(3)]
        e2 = sorted(ext[:2])
        gx = [a.start + b.start for a, b in zip(o, so)]
        hit = sorted({pid for x, y, z, pid in pts if gx[0] <= x < gx[0] + s.shape[0] and gx[1] <= y < gx[1] + s.shape[1] and gx[2] - 2 <= z < gx[2] + s.shape[2] + 2
                      and s[min(max(x - gx[0], 0), s.shape[0] - 1), min(max(y - gx[1], 0), s.shape[1] - 1), min(max(z - gx[2], 0), s.shape[2] - 1)]})
        rows.append({"mm3": round(float(s.sum()) * float(np.prod(zo)), 2), "ext": [round(e, 1) for e in ext], "round": round(e2[1] / max(e2[0], 1e-3), 2),
                     "clear": round(float((v <= clear).mean()), 2), "deep": round(float((v <= deep).mean()), 2), "min": round(float(v.min())),
                     "p10": round(float(np.percentile(v, 10))), "core": int((cl[so][s] > 0).sum()), "pin": hit,
                     "passes_now": bool(1 <= s.sum() * np.prod(zo) <= 1000 and e2[1] <= 6 and e2[0] >= 1.5 and e2[1] <= 2.5 * e2[0]),
                     "at": [int(gx[0]), int(gx[1]), int(gx[2])]})
doc = {"case": case, "air": air, "thr": thr, "clear": clear, "pockets": rows, "pins": len(pins)}
Path(sys.argv[1]).write_text(json.dumps(doc))
print(case, len(rows), "pockets;", sum(r["passes_now"] for r in rows), "pass now;", sum(bool(r["pin"]) for r in rows), "on a pin", flush=True)
