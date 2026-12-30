"""Blind verdicts -> voxel edits. python apply13.py SCORED.json VOX_DIR OUT   (cwd: the data repo; PYTHONPATH: the worktree's src)

An item is applied when the reviewer, not knowing which side was the label, preferred the held-out model's side with
high or medium confidence, and nothing the author fixed says otherwise:
  - a pin or drawing of the author inside the piece (< 2 mm) asking for the present class keeps it
  - wood/bark pieces over 15 cm3 are the convention of the bark's inner edge, not an error: never applied here
    unless the piece was looked at and is in SEEN
  - the bright stripe of DUB_2/29/35/39 is wood (2026-10-28): wood stays, knot there becomes wood, not bark
  - the thin seam between attached bark and wood stays Insect (DUB_16/17/18/22/40) or Crack (DUB_21/30) up to 3 mm across
OUT/DUB_x.npz + OUT/log.json (every item, applied or why not)"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r11"))
from pins_near import pin_points, P  # noqa: E402
N = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
WORD = dict(wood=1, healthy=1, knot=2, rot=3, bark=4, crack=5, insect=6, background=0, bg=0, ignore=7)
# bark pieces over 15 cm3 looked at one by one (fixview.py, 2026-12-23): outer bark left as wood, or bare rayed wood as bark
SEEN = set("""DUB_14#0 DUB_14#1 DUB_16#0 DUB_19#1 DUB_19#2 DUB_21#0 DUB_21#1 DUB_21#2 DUB_21#3 DUB_21#4 DUB_21#5 DUB_24#1 DUB_24#6
DUB_28#3 DUB_30#0 DUB_30#1 DUB_30#3 DUB_31#1 DUB_39#2""".split())
# both sides wrong, the reviewer named the class: one gallery in sound wood, a crack in a knot, the gap under lifted bark
HAND = {"DUB_17#26": 6, "DUB_17#33": 6, "DUB_18#12": 6, "DUB_18#29": 6, "DUB_23#27": 6, "DUB_23#38": 6, "DUB_23#39": 6,
        "DUB_22#12": 6, "DUB_22#34": 6, "DUB_40#38": 6, "DUB_10#17": 0, "DUB_12#10": 5}
STRIPE, SEAM = {2, 29, 35, 39}, {16: 6, 17: 6, 18: 6, 22: 6, 40: 6, 21: 5, 30: 5}
rows, vd, out = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
by = defaultdict(list); log = []; tot = Counter()
for r in rows:
    by[r["id"].split("#")[0]].append(r)


def cls(t):
    if isinstance(t, int): return t
    t = str(t or "").lower()
    return next((v for k, v in WORD.items() if k in t), None)


for case, rs in sorted(by.items()):
    n = int(case[4:]); V = np.load(vd / f"{case}_vox.npz")
    sp = np.array(nib.load(f"data/annotation/r12/after/{case}.nii.gz").header.get_zooms()[:3], float)
    pins = [(p["id"], cls(p.get("target")), pin_points(p)) for p in P.load(case) if not str(p["id"]).lower().startswith("c")]
    A = []
    for r in rs:
        was, to = (N.index(v) for v in r["pair"].split(">")); why = None
        if r["id"] in HAND: to = HAND[r["id"]]
        elif r["r"] != "model": why = "verdict " + r["r"]
        elif r["c"] == "low": why = "low confidence"
        elif {was, to} == {1, 4} and r["mm3"] > 15000 and r["id"] not in SEEN: why = "bark line convention"
        elif n in STRIPE and to == 4 and was == 1: why = "stripe is wood"
        v = V["p" + r["id"].split("#")[1]].astype(int)
        if why is None and n in STRIPE and to == 4 and was == 2: to = 1
        if why is None and to != was and SEAM.get(n) == was and to in (0, 1, 4):
            o = v.min(0) - 1; m = np.zeros(v.max(0) - o + 2, bool); m[tuple((v - o).T)] = True
            w = max(2 * ndi.distance_transform_edt(m[:, :, k]).max() for k in range(0, m.shape[2], 3)) * sp[0]
            if w <= 3.0: why = f"seam {w:.1f} mm"
        if why is None and pins:
            t = cKDTree(v * sp)
            for pid, c, q in pins:
                if c == was and len(q) and t.query(q * sp, distance_upper_bound=2.0)[0].min() < 2.0:
                    why = f"author pin {pid}"; break
        tot[why.split(" ")[0] if why else "APPLIED"] += 1
        log.append(dict(id=r["id"], pair=r["pair"], to=N[to], mm3=r["mm3"], c=r["c"], applied=why is None, reason=why))
        if why is None and to != was: A.append(np.column_stack([v, np.full(len(v), to), np.full(len(v), was)]))
    if A:
        a = np.concatenate(A); _, i = np.unique(a[:, :3], axis=0, return_index=True); a = a[i]
        np.savez_compressed(out / f"{case}.npz", x=a[:, 0].astype(np.uint16), y=a[:, 1].astype(np.uint16), z=a[:, 2].astype(np.uint16), to=a[:, 3].astype(np.uint8), was=a[:, 4].astype(np.uint8))
json.dump(log, open(out / "log.json", "w"), indent=0); print(dict(tot))
c = Counter(); [c.update({l["pair"].split(">")[0] + ">" + l["to"]: l["mm3"]}) for l in log if l["applied"]]; print({k: round(v / 1000, 1) for k, v in c.most_common()}, "cm3")
print([l["id"] + " " + l["reason"] for l in log if l["reason"] and l["reason"].startswith("author")][:40])
