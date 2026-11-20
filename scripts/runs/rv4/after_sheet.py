"""Before/after crops: python after_sheet.py OUT_DIR MODE CASE [CASE...]
MODE pins: each new pin (release 2026-10-27) as CT | 2026-10-27 labels | rebuilt labels with the drawn parts in yellow;
MODE changes: N random crops where the labels changed away from every pin (collateral of the systematic rules), with
the change outlined in cyan. Page orientation (rows: y flipped, columns: x)."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from wood_seg.annotation import pins as pm

REL = Path("data/release/final_labels_2026-10-27/logs")
RGB = {1: (60, 200, 60), 2: (240, 150, 25), 3: (160, 60, 220), 4: (150, 100, 50), 5: (255, 0, 0), 6: (0, 130, 255), 7: (128, 128, 128)}
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
mode = sys.argv[2]
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"] if p.get("view") == "x"]
NEW = [p for p in P if p.get("release") == "2026-10-27"]
def ov(g, l):
    rgb = np.stack([g] * 3, -1).copy()
    e = np.zeros(l.shape, bool); e[1:] |= l[1:] != l[:-1]; e[:-1] |= l[1:] != l[:-1]; e[:, 1:] |= l[:, 1:] != l[:, :-1]; e[:, :-1] |= l[:, 1:] != l[:, :-1]
    for k, col in RGB.items():
        mm = l == k; rgb[mm] = 0.55 * rgb[mm] + 0.45 * np.array(col); rgb[mm & e] = 0.3 * rgb[mm & e] + 0.7 * np.array(col)
    return rgb
tl = lambda a: np.flipud(np.transpose(a, (1, 0, 2)))
def tile(C, B, A, lo, hi, x0, x1, y0, y1, mark, head):
    g = np.clip((C[x0:x1, y0:y1] - lo) / (hi - lo) * 255, 0, 255)
    pa = [np.stack([g] * 3, -1), ov(g, B[x0:x1, y0:y1]), ov(g, A[x0:x1, y0:y1])]
    m = mark[x0:x1, y0:y1]
    for q in pa[1:]:
        q[m] = (255, 255, 0) if mode == "pins" else (0, 255, 255)
    sep = np.full((y1 - y0, 2, 3), 255)
    im = np.concatenate([tl(pa[0]), sep, tl(pa[1]), sep, tl(pa[2])], 1).astype(np.uint8)
    s = 3 if max(x1 - x0, y1 - y0) < 140 else 2 if max(x1 - x0, y1 - y0) < 260 else 1
    im = np.kron(im, np.ones((s, s, 1), np.uint8))
    c = Image.new("RGB", (max(im.shape[1], 600), im.shape[0] + 16), "white")
    c.paste(Image.fromarray(im), (0, 16)); ImageDraw.Draw(c).text((2, 2), head, fill=(0, 0, 0))
    return c
def flush(tiles, name):
    k, sheet, h = 0, [], 0
    for t in tiles + [None]:
        if t is None or (sheet and h + t.height > 2400):
            if sheet:
                W = max(q.width for q in sheet); S = Image.new("RGB", (W, sum(q.height + 6 for q in sheet)), "white"); y = 0
                for q in sheet: S.paste(q, (0, y)); y += q.height + 6
                S.save(out / f"{name}_{k}.png"); k += 1
            sheet, h = [], 0
        if t is not None: sheet.append(t); h += t.height + 6
for case in sys.argv[3:]:
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text()); lo, hi = meta["window"]
    ct = nib.load(meta["ct"]).dataobj
    bef = nib.load(str(REL / f"{case}.nii.gz")).dataobj
    aft = nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj
    recs = {}
    pj = d / "pins.json"
    for r in (json.loads(pj.read_text())["pins"] if pj.exists() else []):
        recs.setdefault(r.get("fill_of") or r.get("stroke_of") or r["id"], []).append(r)
    tiles = []
    if mode == "pins":
        for p in sorted([p for p in NEW if p["case"] == case], key=lambda p: p["n"]):
            z = int(p["z"])
            C = np.asarray(ct[:, :, z], np.float32); B = np.asarray(bef[:, :, z], np.uint8); A = np.asarray(aft[:, :, z], np.uint8)
            mark = np.zeros(B.shape, bool); allx, ally = [], []
            for t in (pm.parts(p) or [{"pts": [[p["x"], p["y"]]], "fill": False}]):
                xs, ys = pm.area(t["pts"]) if t.get("fill") else (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
                ok = (xs >= 0) & (ys >= 0) & (xs < B.shape[0]) & (ys < B.shape[1]); xs, ys = xs[ok], ys[ok]
                f = np.zeros(B.shape, bool); f[xs, ys] = True
                mark |= (f & ~ndi.binary_erosion(f)) if t.get("fill") else f
                allx += list(xs); ally += list(ys)
            m = 18
            x0, x1 = max(min(allx) - m, 0), min(max(allx) + m + 1, B.shape[0]); y0, y1 = max(min(ally) - m, 0), min(max(ally) + m + 1, B.shape[1])
            if x1 - x0 < 70: c0 = (x0 + x1) // 2; x0, x1 = max(c0 - 35, 0), min(c0 + 35, B.shape[0])
            if y1 - y0 < 70: c0 = (y0 + y1) // 2; y0, y1 = max(c0 - 35, 0), min(c0 + 35, B.shape[1])
            rs = recs.get(p["id"], [])
            okn = sum(bool(r.get("ok")) for r in rs)
            head = f"{case} #{p['n']} f{p['frame']} -> {p.get('target')} | holds {okn}/{len(rs)}" + \
                   "".join(f" | {r['rule']}" + (f" {r.get('share')}" if "share" in r else "") for r in rs[:2])
            tiles.append(tile(C, B, A, lo, hi, x0, x1, y0, y1, mark, head))
        flush(tiles, f"{case}_pins")
    else:
        N = int(sys.argv[3 + 0]) if False else 24
        rng = np.random.default_rng(0)
        zs = rng.choice(np.arange(bef.shape[2]), size=min(400, bef.shape[2]), replace=False)
        cand = []
        pz = [(int(p["z"]), int(p["x"]), int(p["y"])) for p in P if p["case"] == case]
        half = pm.reach(d, bef.shape[2])
        for z in sorted(zs):
            B = np.asarray(bef[:, :, z], np.uint8); A = np.asarray(aft[:, :, z], np.uint8)
            ch = (B != A)
            if not ch.any(): continue
            lab, n = ndi.label(ch)
            for i, sl in enumerate(ndi.find_objects(lab), 1):
                cx, cy = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
                if any(abs(z - q[0]) <= half and abs(cx - q[1]) < 60 and abs(cy - q[2]) < 60 for q in pz): continue
                cand.append((int((lab[sl] == i).sum()), z, cx, cy, f"{NAMES[int(np.bincount(B[lab == i]).argmax())]}->{NAMES[int(np.bincount(A[lab == i]).argmax())]}"))
        cand.sort(reverse=True)
        pick = cand[:12] + [cand[k] for k in rng.choice(len(cand), size=min(12, max(len(cand) - 12, 0)), replace=False) + 12] if len(cand) > 12 else cand
        for size, z, cx, cy, what in pick:
            C = np.asarray(ct[:, :, z], np.float32); B = np.asarray(bef[:, :, z], np.uint8); A = np.asarray(aft[:, :, z], np.uint8)
            x0, x1 = max(cx - 40, 0), min(cx + 40, B.shape[0]); y0, y1 = max(cy - 40, 0), min(cy + 40, B.shape[1])
            ch = B != A
            mark = ch & ~ndi.binary_erosion(ch)
            tiles.append(tile(C, B, A, lo, hi, x0, x1, y0, y1, np.zeros_like(mark), f"{case} z{z} ({cx},{cy}) {size} vox {what}"))
        flush(tiles, f"{case}_changes")
        print(case, len(cand), "change pieces", flush=True)
    print(case, mode, len(tiles), flush=True)
