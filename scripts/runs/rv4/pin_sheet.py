"""Before/after crops at pins: python pin_sheet.py GROUP MAX -> ~/rv4/sheets/<group>.png
GROUP: a key of GROUPS below. Before = release 2026-10-26, after = data/annotation/cases/<log>/final."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
REL = Path("data/release/final_labels_2026-10-26/logs")
RGB = {2: (230, 140, 20), 3: (160, 60, 200), 4: (150, 90, 40), 5: (240, 30, 30), 6: (30, 140, 240), 7: (128, 128, 128)}
P = json.load(open("data/annotation/human_review2/pins_2026-10-26.json"))["pins"]
GROUPS = {
    "wood_to_bark": lambda p: p["target"] == "Bark" and p["label_new"] != "Bark",
    "bark_to_wood": lambda p: p["target"] == "Healthy wood" and p["label_new"] == "Bark",
    "insect": lambda p: p["target"] == "Insect damage",
    "rot": lambda p: p["target"] == "Rot",
    "crack": lambda p: p["target"] == "Crack",
    "knot": lambda p: p["label_new"] == "Knot" or p["target"] == "Knot",
}
group, mx = sys.argv[1], int(sys.argv[2])
if group == "fails":
    import glob
    bad = {r["id"] for f in glob.glob("data/annotation/cases/*/pins.json") for r in json.load(open(f))["pins"] if not r["ok"]}
    GROUPS["fails"] = lambda p: p["id"] in bad
sel = sorted([p for p in P if p.get("target") and GROUPS[group](p)], key=lambda p: (p["case"], p["n"]))
step = max(len(sel) // mx, 1)
sel = sel[::step][:mx]
recs = {}
tiles = []
cache = {}
for p in sel:
    c = p["case"]
    if c not in cache:
        cache.clear()
        meta = json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())
        ld = lambda f, t: np.asanyarray(nib.load(str(f)).dataobj).astype(t)
        cache[c] = (ld(meta["ct"], np.float32), ld(REL / f"{c}.nii.gz", np.uint8),
                    ld(Path("data/annotation/cases") / c / "final" / f"{c}.nii.gz", np.uint8), meta)
        pj = Path("data/annotation/cases") / c / "pins.json"
        recs.update({r["id"]: r for r in json.loads(pj.read_text())["pins"]} if pj.exists() else {})
    ct, before, after, meta = cache[c]
    x, y, z = p["x"], p["y"], p["z"]
    H = 30
    sx, sy = slice(max(x - H, 0), x + H), slice(max(y - H, 0), y + H)
    lo, hi = meta["window"]
    g = np.clip((ct[sx, sy, z] - lo) / (hi - lo) * 255, 0, 255)
    def ov(L):
        rgb = np.stack([g] * 3, -1).copy(); l = L[sx, sy, z]
        e = np.zeros(l.shape, bool); e[1:] |= l[1:] != l[:-1]; e[:, 1:] |= l[:, 1:] != l[:, :-1]
        for k, col in RGB.items():
            m = l == k; rgb[m] = 0.6 * rgb[m] + 0.4 * np.array(col); rgb[m & e] = col
        return rgb
    panels = [np.stack([g] * 3, -1), ov(before), ov(after)]
    for im in panels:
        px, py = x - sx.start, y - sy.start
        for d in range(-4, 5):
            if abs(d) > 1:
                if 0 <= px + d < im.shape[0]: im[px + d, py] = (255, 255, 0)
                if 0 <= py + d < im.shape[1]: im[px, py + d] = (255, 255, 0)
    t = np.concatenate([np.flipud(np.transpose(q, (1, 0, 2))) for q in panels], 1)
    t = np.concatenate([t[:, :t.shape[1] // 3], np.full((t.shape[0], 2, 3), 255), t[:, t.shape[1] // 3: 2 * t.shape[1] // 3],
                        np.full((t.shape[0], 2, 3), 255), t[:, 2 * t.shape[1] // 3:]], 1).astype(np.uint8)
    im = Image.fromarray(np.ascontiguousarray(t)).resize((t.shape[1] * 3, t.shape[0] * 3), Image.NEAREST)
    r = recs.get(p["id"], {})
    names = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
    txt = f"{c} f{p['frame']} #{p['n']} ->{p['target'][:6]} now {names[int(after[x, y, z])]} {'OK' if names[int(after[x,y,z])][:3]==p['target'][:3].lower() else 'NO'} rules:{names[r.get('label', 0)] if r else '?'}"
    ImageDraw.Draw(im).rectangle((0, 0, im.size[0], 12), fill=(0, 0, 0)); ImageDraw.Draw(im).text((2, 1), txt, fill=(255, 255, 0))
    tiles.append(np.array(im))
W = max(t.shape[1] for t in tiles); Hh = max(t.shape[0] for t in tiles); ncol = 2
rows = (len(tiles) + ncol - 1) // ncol
sheet = np.full((rows * (Hh + 4), ncol * (W + 4), 3), 255, np.uint8)
for i, t in enumerate(tiles):
    rr, cc = divmod(i, ncol); sheet[rr * (Hh + 4):rr * (Hh + 4) + t.shape[0], cc * (W + 4):cc * (W + 4) + t.shape[1]] = t
out = Path.home() / "rv4" / "sheets"; out.mkdir(parents=True, exist_ok=True)
Image.fromarray(sheet).save(out / f"{group}.png"); print(group, len(sel))
