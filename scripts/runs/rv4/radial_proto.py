"""Prototype: a radial plane through the log axis at an angle, CT | labels, with the pins near it marked.
python radial_proto.py OUT CASE ANGLE_DEG [CASE ANGLE ...]"""
import json, math, sys, ast
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
args = sys.argv[2:]
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"] if p.get("target")]
RGB = {1: (60, 200, 60), 2: (240, 150, 25), 3: (160, 60, 220), 4: (150, 100, 50), 5: (255, 0, 0), 6: (0, 130, 255),
       7: (128, 128, 128)}
for case, ang in zip(args[::2], map(float, args[1::2])):
    d = Path("data/annotation/cases") / case
    meta = json.load(open(d / "meta.json"))
    ct = np.asarray(nib.load(meta["ct"]).dataobj, np.float32)
    lab = np.asarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj, np.uint8)
    zo = meta["zooms"]
    valid = np.flatnonzero(~(lab == 7).all(axis=(0, 1)) & (lab != 0).any(axis=(0, 1)))
    z0, z1 = int(valid.min()), int(valid.max()) + 1
    m2 = ((lab != 0) & (lab != 7))[:, :, z0:z1:20].any(axis=2)
    xs, ys = np.nonzero(m2)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    R = int(max(xs.max() - xs.min(), ys.max() - ys.min()) / 2) + 8
    step = max(int(round(zo[0] / zo[2])), 1)
    zs = np.arange(z0, z1, step)
    th = math.radians(ang)
    s = np.arange(-R, R + 1)
    px, py = cx + s * math.cos(th), cy + s * math.sin(th)
    C = np.zeros((len(s), len(zs)), np.float32)
    L = np.zeros((len(s), len(zs)), np.uint8)
    ix = np.clip(np.rint(px).astype(int), 0, lab.shape[0] - 1)
    iy = np.clip(np.rint(py).astype(int), 0, lab.shape[1] - 1)
    for j, z in enumerate(zs):
        C[:, j] = ndi.map_coordinates(ct[:, :, z], [px, py], order=1, mode="nearest")
        L[:, j] = lab[ix, iy, z]
    lo, hi = np.percentile(C, 1), np.percentile(C, 99.5)
    g = np.clip((C - lo) / (hi - lo) * 255, 0, 255)
    rgb = np.stack([g] * 3, -1)
    ov = rgb.copy()
    for k, col in RGB.items():
        mm = L == k
        ov[mm] = 0.55 * ov[mm] + 0.45 * np.array(col)
    H = len(s)
    img = np.concatenate([rgb[::-1], np.full((6, len(zs), 3), 255), ov[::-1]], 0).astype(np.uint8)   # s up
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    n = 0
    for p in P:
        if p["case"] != case or p.get("view") != "x":
            continue
        ps = p.get("parts") or ([{"pts": p["stroke"]}] if p.get("stroke") else [])
        if isinstance(ps, str):
            ps = ast.literal_eval(ps)
        qs = [tuple(q) for t in ps for q in t["pts"]] or [(p["x"], p["y"])]
        for q in qs:
            dx, dy = q[0] - cx, q[1] - cy
            if abs(-math.sin(th) * dx + math.cos(th) * dy) > 6:          # farther than 6 voxels from the plane
                continue
            i = math.cos(th) * dx + math.sin(th) * dy + R
            j = (p["z"] - z0) / step
            for top in (0, H + 6):
                dr.point((j, top + (H - 1 - i)), fill=(255, 255, 0))
            n += 1
    im.save(out / f"{case}_radial_{int(ang)}.png")
    print(case, ang, "plane", im.size, "pin points within 6 voxels", n, "z", z0, z1, "step", step, flush=True)
