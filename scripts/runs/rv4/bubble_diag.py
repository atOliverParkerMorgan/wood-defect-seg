"""Closed air (Background) pockets in the bark of the final labels: sizes, shell, and the user's pins on them.
python bubble_diag.py OUT.json CASE [CASE...]"""
import json, sys, ast
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from wood_seg.annotation import pins as P
out_f, cases = sys.argv[1], sys.argv[2:]
pins = json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"]
res = {}
for case in cases:
    d = Path("data/annotation/cases") / case
    meta = json.load(open(d / "meta.json"))
    zooms = [float(z) for z in meta["zooms"]]
    vox = float(np.prod(zooms))
    lab = np.asarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj, np.uint8)
    lp = d / "bark" / "layer_refined.nii.gz"
    layer = np.asarray(nib.load(str(lp if lp.exists() else d / "bark" / "layer.nii.gz")).dataobj, np.uint8)
    bg = lab == 0
    comp, n = ndi.label(bg, np.ones((3, 3, 3), bool))
    sizes = np.bincount(comp.ravel(), minlength=n + 1)
    border = np.zeros(n + 1, bool)
    for ax in range(3):
        for s in (0, -1):
            border[np.unique(np.take(comp, s, axis=ax))] = True   # touches the volume's border: the outside air
    small = np.flatnonzero((sizes * vox <= 200) & ~border & (np.arange(n + 1) > 0))
    keep = np.zeros(n + 1, bool); keep[small] = True
    isl = np.where(keep[comp], comp, 0)
    grown = ndi.grey_dilation(isl, footprint=ndi.generate_binary_structure(3, 1))
    shell = (grown > 0) & (isl == 0)
    tot = np.bincount(grown[shell], minlength=n + 1)
    by = {k: np.bincount(grown[shell & (lab == k)], minlength=n + 1) for k in range(1, 8)}
    inlay = np.bincount(isl[(isl > 0) & (layer == 2)], minlength=n + 1)   # voxels in the layer's bark
    del grown, shell
    hit = {}
    for p in pins:
        if p["case"] != case: continue
        z = int(p["z"]); pts = [(int(p["x"]), int(p["y"]))]
        ps = p.get("parts"); ps = ast.literal_eval(ps) if isinstance(ps, str) else (ps or [])
        for t in ps:
            if t.get("fill"):
                xs, ys = P.area(t["pts"]); pts += list(zip(xs.tolist(), ys.tolist()))
            else: pts += [tuple(q) for q in t["pts"]]
        ids = set()
        for x, y in pts:
            if 0 <= x < lab.shape[0] and 0 <= y < lab.shape[1]:
                c = isl[max(x-1,0):x+2, max(y-1,0):y+2, z]
                ids |= set(int(v) for v in np.unique(c) if v)
        for i in ids: hit.setdefault(i, []).append(f"#{p['n']} {p['target']}")
    rows = []
    for i in small:
        t = max(tot[i], 1)
        rows.append({"id": int(i), "mm3": round(sizes[i] * vox, 2), "bark": round(by[4][i] / t, 2), "wood": round(by[1][i] / t, 2),
                     "insect": round(by[6][i] / t, 2), "crack": round(by[5][i] / t, 2), "in_layer_bark": round(inlay[i] / sizes[i], 2),
                     "pins": hit.get(int(i), [])})
    res[case] = rows
    for th in (0.5, 0.6, 0.8):
        for mx in (10, 30, 100, 200):
            sel = [r for r in rows if r["bark"] >= th and r["mm3"] <= mx]
            print(case, f"bark>={th} <= {mx} mm3:", len(sel), "pockets", round(sum(r["mm3"] for r in sel), 1), "mm3",
                  "pins:", sorted({q for r in sel for q in r["pins"]})[:12], flush=True)
    del comp, isl, lab, layer, bg
json.dump(res, open(out_f, "w"))
