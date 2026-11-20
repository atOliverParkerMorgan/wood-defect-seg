"""Why the air under the user's new insect/crack pins was not a hole or a crack: per pin, the Background components of
the released labels inside the log within its area (or at its points), with the void step's numbers.
python void_diag.py OUT.json CASE [CASE...]"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from wood_seg.annotation import pins as pm, voids

REL = Path("data/release/final_labels_2026-10-27/logs")
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"]
     if p.get("release") == "2026-10-27" and p.get("target") in ("Insect damage", "Crack") and p["view"] == "x"]
res = []
for case in sys.argv[2:]:
    ps = [p for p in P if p["case"] == case]
    if not ps: continue
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
    zo = [float(v) for v in meta["zooms"]]
    ctv = nib.load(meta["ct"]); ct = np.asanyarray(ctv.dataobj).astype(np.float32)
    lab = np.asanyarray(nib.load(str(REL / f"{case}.nii.gz")).dataobj).astype(np.uint8)
    log = np.zeros(lab.shape, bool)
    for z in range(lab.shape[2]):
        m = (lab[:, :, z] != 0) & (lab[:, :, z] != 7)
        if m.any(): log[:, :, z] = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=2))
    thr = float(json.loads((Path("data/annotation/cases") / case / "background.json").read_text()).get("stats", {}).get("air_threshold", -600)) \
        if False else None
    from wood_seg.annotation import background
    thr = float(background.air_threshold(ct))
    air = voids.air_level(ct, log)
    clear = (air + thr) / 2
    for p in ps:
        z = int(p["z"])
        cells = []
        for t in (pm.parts(p) or [{"pts": [[p["x"], p["y"]]], "fill": False}]):
            xs, ys = pm.area(t["pts"]) if t.get("fill") else (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
            cells += list(zip(xs.tolist(), ys.tolist()))
        R = 40
        xs = np.array([c[0] for c in cells]); ys = np.array([c[1] for c in cells])
        o = (slice(max(xs.min() - R, 0), xs.max() + R), slice(max(ys.min() - R, 0), ys.max() + R), slice(max(z - R, 0), z + R))
        bg = (lab[o] == 0) & log[o]
        cl, k = ndi.label(bg, np.ones((3, 3, 3), bool))
        here = set(int(cl[x - o[0].start, y - o[1].start, z - o[2].start]) for x, y in cells
                   if 0 <= x - o[0].start < cl.shape[0] and 0 <= y - o[1].start < cl.shape[1]) - {0}
        comps = []
        for i in sorted(here):
            m = cl == i
            ob = ndi.find_objects(m.astype(np.uint8))[0]
            ext = [(ob[a].stop - ob[a].start) * zo[a] for a in range(3)]
            v = ct[o][m]
            sh = ndi.binary_dilation(m, np.ones((3, 3, 3), bool)) & ~m
            shell = {nm: int((lab[o][sh] == c).sum()) for c, nm in enumerate(["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"])}
            shell["outside"] = int((~log[o][sh]).sum())
            touches_box = any(ob[a].start == 0 or ob[a].stop == m.shape[a] for a in range(3))
            comps.append({"vox": int(m.sum()), "mm3": round(float(m.sum()) * np.prod(zo), 1), "ext_mm": [round(e, 1) for e in ext],
                          "clear_share": round(float((v <= clear).mean()), 2), "ct_med": round(float(np.median(v))),
                          "shell": shell, "touches_box": touches_box})
        lab_cells = np.bincount([int(lab[x, y, z]) for x, y in cells], minlength=8).tolist()
        ctc = [float(ct[x, y, z]) for x, y in cells]
        res.append({"case": case, "n": p["n"], "frame": p["frame"], "target": p["target"], "cells": len(cells), "labels": lab_cells,
                    "ct_min": round(min(ctc)), "ct_med": round(float(np.median(ctc))), "thr": round(thr), "clear": round(clear), "air": round(air),
                    "comps": comps})
    print(case, len(ps), flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
