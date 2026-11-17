"""Insect from the crack codes (code 2) that is not confined to a cross-section: 26-components of code==INSECT,
their extent along the log and their sheet normal. python code_insect_probe.py <i> (31 logs, then 21 parts)
-> ~/review_probe/codes/<case>.json"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
REPO = Path.home() / "wood-defect-seg"
logs = sorted(d.name for d in (REPO / "data/annotation/cases").iterdir() if (d / "meta.json").exists())
parts = sorted(p.name[:-7] for p in (REPO / "data/raw/labels_bark_v2").glob("*.nii.gz"))
i = int(sys.argv[1])
case = (logs + parts)[i]
p = REPO / "data/annotation/cases" / case / "crack/codes.nii.gz" if i < len(logs) else REPO / "data/annotation/gold_crack" / case / "crack/codes.nii.gz"
img = nib.load(str(p)); zo = [float(z) for z in img.header.get_zooms()[:3]]
code = np.asarray(img.dataobj, np.uint8)
cl, k = ndi.label(code == 2, np.ones((3, 3, 3), bool))
out = []
for j, s in enumerate(ndi.find_objects(cl), start=1):
    pts = np.argwhere(cl[s] == j)
    along = (s[2].stop - s[2].start) * zo[2]
    q = (pts + [x.start for x in s]) * zo
    if len(q) > 200000: q = q[:: len(q) // 200000 + 1]
    w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T) + 1e-9 * np.eye(3)) if len(q) > 3 else (None, np.eye(3))
    cosn = abs(float(v[2, 0]))
    out.append({"j": j, "vox": int(len(pts)), "along_mm": round(along, 1), "normal_cos_axis": round(cosn, 2),
                "z": [s[2].start, s[2].stop], "point": [int(x) for x in pts[len(pts) // 2] + [x.start for x in s]]})
long_sheets = [o for o in out if o["along_mm"] >= 10 and o["normal_cos_axis"] <= 0.5]
doc = {"case": case, "zooms": zo, "insect_code_vox": int((code == 2).sum()), "components": len(out),
       "long_sheet_vox": sum(o["vox"] for o in long_sheets), "long_sheets": sorted(long_sheets, key=lambda o: -o["vox"])[:20]}
(Path.home() / "review_probe" / "codes").mkdir(parents=True, exist_ok=True)
(Path.home() / "review_probe" / "codes" / f"{case}.json").write_text(json.dumps(doc, indent=1))
print(case, doc["insect_code_vox"], "long sheets", doc["long_sheet_vox"], len(long_sheets), flush=True)
