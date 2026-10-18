"""Insect from the crack codes (code 2) inside a crack that runs along the log: per log, the code-2 voxels whose
old crack component (labels before the crack redraw) is a sheet at least 10 mm along the log with its normal across
the axis. python code_insect_probe2.py <i>  (logs with insect codes, then gold parts dub_37_part1/4)"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
REPO = Path.home() / "wood-defect-seg"
CASES = ["DUB_14", "DUB_16", "DUB_17", "DUB_18", "DUB_20", "DUB_22", "DUB_23", "DUB_36", "DUB_40", "dub_37_part1", "dub_37_part4"]
case = CASES[int(sys.argv[1])]
if case.startswith("DUB"):
    cp = REPO / "data/annotation/cases" / case / "crack/codes.nii.gz"
    op = Path.home() / "final_run/final_before" / f"{case}.nii.gz"
else:
    cp = REPO / "data/annotation/gold_crack" / case / "crack/codes.nii.gz"
    op = REPO / "data/raw/labels_bark_v2" / f"{case}.nii.gz"
img = nib.load(str(cp)); zo = np.array([float(z) for z in img.header.get_zooms()[:3]])
code = np.asarray(img.dataobj, np.uint8); old = np.asarray(nib.load(str(op)).dataobj, np.uint8)
ins = code == 2
cl, k = ndi.label(old == 5, np.ones((3, 3, 3), bool))
ids = np.unique(cl[ins]); ids = ids[ids > 0]
objs = ndi.find_objects(cl)
res, sheet_vox = [], 0
for i in ids:
    s = objs[i - 1]
    along = (s[2].stop - s[2].start) * zo[2]
    pts = (np.argwhere(cl[s] == i) + [q.start for q in s]) * zo
    if len(pts) > 200000: pts = pts[:: len(pts) // 200000 + 1]
    w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T) + 1e-9 * np.eye(3))
    cosn = abs(float(v[2, 0])); sd = np.sqrt(np.maximum(w, 0))
    nin = int((ins & (cl == i)).sum()) if (s[2].stop - s[2].start) * (s[0].stop - s[0].start) < 1e9 else 0
    sub = ins[s] & (cl[s] == i); nin = int(sub.sum())
    long_sheet = along >= 10 and cosn <= 0.5
    if long_sheet: sheet_vox += nin
    res.append({"old_comp": int(i), "insect_code_vox": nin, "along_mm": round(along, 1), "normal_cos": round(cosn, 2),
                "sd_mm": [round(float(x), 1) for x in sd], "long_sheet": bool(long_sheet), "z": [s[2].start, s[2].stop]})
doc = {"case": case, "insect_code_vox": int(ins.sum()), "in_old_crack": int((ins & (cl > 0)).sum()),
       "in_long_sheet": sheet_vox, "comps": sorted(res, key=lambda r: -r["insect_code_vox"])[:25]}
(Path.home() / "review_probe" / "codes2").mkdir(parents=True, exist_ok=True)
(Path.home() / "review_probe" / "codes2" / f"{case}.json").write_text(json.dumps(doc, indent=1))
print(case, "insect code", doc["insect_code_vox"], "in old crack", doc["in_old_crack"], "in long sheets", sheet_vox, flush=True)
