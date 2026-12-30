"""Round 14: does each correction pin of the author reach the whole tissue it points at? python pins_reach.py LABELS_DIR PINS.json OUT.json CASE
A pin says "X should be Y". Around it (12 mm) the connected tissue of the same CT (smoothed, +-60 HU of the pin) should be Y, not X.
share = part of that tissue still X. A high share: the pin was applied around itself only, or X and Y look alike in the CT (look before editing)."""
import json, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r13")); from steps_view import load_ct
ID = {"background": 0, "healthy wood": 1, "wood": 1, "knot": 2, "rot": 3, "bark": 4, "crack": 5, "insect damage": 6, "insect": 6}
labs, pins, out, case = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3]), sys.argv[4]
pins = pins if isinstance(pins, list) else pins.get("pins", pins.get("items")); im = nib.load(str(labs / f"{case}.nii.gz")); sp = np.array(im.header.get_zooms()[:3], float)
lab = np.asarray(im.dataobj).astype(np.uint8); ct = load_ct(case); res = []
for p in pins:
    a, b = ID.get(str(p.get("label_new") or p.get("label_before")).lower()), ID.get(str(p.get("target")).lower())
    if p["case"] != case or b is None or a is None or a == b: continue
    c = np.array([p["x"], p["y"], p["z"]]); h = np.ceil(12 / sp).astype(int); lo = np.maximum(c - h, 0); g = tuple(slice(l, min(q + k + 1, n)) for l, q, k, n in zip(lo, c, h, lab.shape))
    L, C, o = lab[g], np.asarray(ct[g], np.float32), tuple(c - lo); air = C < -600; s = ndi.gaussian_filter(np.where(air, 0, C), 1.2 / sp) / np.maximum(ndi.gaussian_filter((~air).astype(np.float32), 1.2 / sp), .05)
    m = (air if air[o] else ~air & (abs(s - s[o]) < 60)) & np.isin(L, (a, b)); q, _ = ndi.label(m); k = q[o]; r = dict(id=p["id"], x=p["x"], y=p["y"], z=p["z"], was=a, to=b, now=int(L[o]))
    if k: m = q == k; r.update(cm3=round(float(m.sum() * sp.prod() / 1000), 2), share=round(float((L[m] == a).mean()), 2))
    res.append(r)
out.mkdir(parents=True, exist_ok=True); (out / f"{case}.json").write_text(json.dumps(res)); print(case, len(res), flush=True)
