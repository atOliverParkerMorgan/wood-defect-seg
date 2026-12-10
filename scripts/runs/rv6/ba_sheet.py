"""Round 4 before/after: python ba_sheet.py OUT CASE z1,z2,... [mouths]
Per slice: CT | 2026-10-29 labels (~/rv6/final_before) | round-4 labels, page orientation, the user's drawings of that
slice in yellow. 'mouths': instead of z, the 4 slices with the most Background->Crack, cropped around the changes."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from PIL import Image, ImageDraw
from wood_seg.annotation import pins as pm
RGB = {1: (60, 200, 60), 2: (240, 150, 25), 3: (160, 60, 220), 4: (150, 100, 50), 5: (255, 0, 0), 6: (0, 130, 255), 7: (128, 128, 128)}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); case = sys.argv[2]
d = Path("data/annotation/cases") / case; meta = json.loads((d / "meta.json").read_text())
ct = nib.load(meta["ct"]).dataobj; lo, hi = meta["window"]
B = np.asanyarray(nib.load(str(Path.home() / "rv6/final_before" / f"{case}.nii.gz")).dataobj)
A = np.asanyarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj)
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-11-08.json"))["pins"] if p["case"] == case and p.get("view") == "x"]
def ov(g, l):
    rgb = np.stack([g] * 3, -1).copy()
    for k, col in RGB.items():
        m = l == k; rgb[m] = 0.55 * rgb[m] + 0.45 * np.array(col)
    return rgb
tl = lambda a: np.flipud(np.transpose(a, (1, 0, 2)))
if sys.argv[3] == "mouths":
    zs = []
    for z in range(A.shape[2]):
        a, b = np.asarray(A[:, :, z]), np.asarray(B[:, :, z])
        zs.append(int(((b == 0) & (a == 5)).sum()))
    zs = np.array(zs); order = np.argsort(-zs)
    pick = []
    for z in order:
        if zs[z] == 0 or len(pick) >= 4: break
        if all(abs(z - q) > 40 for q in pick): pick.append(int(z))
    print("mouth vox per slice: total", int(zs.sum()), "slices with any", int((zs > 0).sum()), "picked", pick, [int(zs[z]) for z in pick])
else:
    pick = [int(z) for z in sys.argv[3].split(",")]
for z in pick:
    c = np.asarray(ct[:, :, z], np.float32); b = np.asarray(B[:, :, z]); a = np.asarray(A[:, :, z])
    g = np.clip((c - lo) / (hi - lo) * 255, 0, 255)
    x0, x1, y0, y1 = 0, c.shape[0], 0, c.shape[1]
    if sys.argv[3] == "mouths":
        m = (b == 0) & (a == 5); xs, ys = np.nonzero(m)
        x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, c.shape[0]); y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 40, c.shape[1])
    pa = [np.stack([g] * 3, -1), ov(g, b), ov(g, a)]
    mark = np.zeros(c.shape, bool)
    for p in P:
        if abs(int(p["z"]) - z) > 2: continue
        for t in pm.parts(p) or []:
            xs, ys = (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
            ok = (xs >= 0) & (ys >= 0) & (xs < c.shape[0]) & (ys < c.shape[1]); mark[xs[ok], ys[ok]] = True
    for q in pa[1:]:
        q[mark] = (255, 255, 0)
    pa = [tl(q[x0:x1, y0:y1]) for q in pa]
    sep = np.full((pa[0].shape[0], 3, 3), 255)
    im = np.concatenate([pa[0], sep, pa[1], sep, pa[2]], 1).astype(np.uint8)
    if sys.argv[3] == "mouths": im = np.kron(im, np.ones((2, 2, 1), np.uint8))
    Image.fromarray(im).save(out / f"{case}_z{z:04d}.png")
    ch = a != b; pairs, cnt = np.unique(np.stack([b[ch], a[ch]]), axis=1, return_counts=True) if ch.any() else (np.zeros((2, 0), int), [])
    print(case, z, {f"{x}->{y}": int(n) for x, y, n in zip(pairs[0], pairs[1], cnt)})
