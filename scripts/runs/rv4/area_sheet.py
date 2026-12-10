"""Crops of the user's new pins (release 2026-10-27, drawn on the page of 2026-10-28) on the labels they were drawn on.
python area_sheet.py OUT_DIR CASE [CASE...]   (cwd: the data repo; code: PYTHONPATH=<worktree>/src)
Per case a sheet (CT | labels with the drawn parts in yellow), in the page's orientation (rows: y flipped, columns: x),
and areas.json: per pin and part the labels it covers, the CT, and the depth under the log surface."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from wood_seg.annotation import pins as pm
from wood_seg.annotation.bark.pipeline import slice_of

REL = Path("data/release/final_labels_2026-10-27/logs")
RGB = {1: (60, 200, 60), 2: (240, 150, 25), 3: (160, 60, 220), 4: (150, 100, 50), 5: (255, 0, 0), 6: (0, 130, 255), 7: (128, 128, 128)}
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"] if p.get("release") == "2026-10-27"]
rows_all = {}
for case in sys.argv[2:]:
    ps = sorted([p for p in P if p["case"] == case and p["view"] == "x"], key=lambda p: p["n"])
    if not ps:
        continue
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
    ct = nib.load(meta["ct"]).dataobj
    lab = nib.load(str(REL / f"{case}.nii.gz")).dataobj
    lo, hi = meta["window"]
    tiles, recs = [], []
    for p in ps:
        z = int(p["z"])
        C = np.asarray(ct[:, :, z], np.float32)
        L = np.asarray(lab[:, :, z], np.uint8)
        log = ndi.binary_fill_holes(ndi.binary_opening(L != 0, iterations=1) & (L != 7))
        depth = ndi.distance_transform_edt(log) * float(meta["zooms"][0])
        parts = pm.parts(p) or [{"pts": [[p["x"], p["y"]]], "fill": False}]
        cells = []
        for k, t in enumerate(parts):
            xs, ys = pm.area(t["pts"]) if t.get("fill") else (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
            ok = (xs >= 0) & (ys >= 0) & (xs < L.shape[0]) & (ys < L.shape[1]); xs, ys = xs[ok], ys[ok]
            cnt = np.bincount(L[xs, ys], minlength=8)
            cells.append((xs, ys, t.get("fill", False)))
            recs.append({"case": case, "n": p["n"], "id": p["id"], "part": k, "fill": bool(t.get("fill")), "target": p.get("target"),
                         "comment": p.get("comment", ""), "z": z, "frame": p["frame"], "voxels": int(xs.size),
                         "labels": {NAMES[i]: int(c) for i, c in enumerate(cnt) if c},
                         "ct_median": float(np.median(C[xs, ys])) if xs.size else None,
                         "depth_mm": [round(float(np.percentile(depth[xs, ys], q)), 2) for q in (0, 50, 100)] if xs.size else None})
        allx = np.concatenate([c[0] for c in cells]); ally = np.concatenate([c[1] for c in cells])
        m = 18
        x0, x1 = max(int(allx.min()) - m, 0), min(int(allx.max()) + m + 1, L.shape[0])
        y0, y1 = max(int(ally.min()) - m, 0), min(int(ally.max()) + m + 1, L.shape[1])
        if x1 - x0 < 70: c0 = (x0 + x1) // 2; x0, x1 = max(c0 - 35, 0), min(c0 + 35, L.shape[0])
        if y1 - y0 < 70: c0 = (y0 + y1) // 2; y0, y1 = max(c0 - 35, 0), min(c0 + 35, L.shape[1])
        g = np.clip((C[x0:x1, y0:y1] - lo) / (hi - lo) * 255, 0, 255)
        l = L[x0:x1, y0:y1]
        rgb_ct = np.stack([g] * 3, -1)
        rgb = rgb_ct.copy()
        e = np.zeros(l.shape, bool); e[1:] |= l[1:] != l[:-1]; e[:-1] |= l[1:] != l[:-1]; e[:, 1:] |= l[:, 1:] != l[:, :-1]; e[:, :-1] |= l[:, 1:] != l[:, :-1]
        for k_, col in RGB.items():
            mm = l == k_; rgb[mm] = 0.55 * rgb[mm] + 0.45 * np.array(col); rgb[mm & e] = 0.3 * rgb[mm & e] + 0.7 * np.array(col)
        mark = np.zeros(l.shape, bool); fillm = np.zeros(l.shape, bool)
        for xs, ys, f in cells:
            sel = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
            (fillm if f else mark)[xs[sel] - x0, ys[sel] - y0] = True
        edge = fillm & ~ndi.binary_erosion(fillm)
        ov = rgb.copy(); ov[edge | mark] = (255, 255, 0)
        tl = lambda a: np.flipud(np.transpose(a, (1, 0, 2)))
        s = 3 if max(x1 - x0, y1 - y0) < 160 else 2
        im = np.concatenate([tl(rgb_ct), np.full((y1 - y0, 2, 3), 255), tl(rgb), np.full((y1 - y0, 2, 3), 255), tl(ov)], 1).astype(np.uint8)
        im = np.kron(im, np.ones((s, s, 1), np.uint8))
        lab_s = ", ".join(f"{k[:5]} {v}" for k, v in sorted(recs[-1]["labels"].items(), key=lambda kv: -kv[1])[:4]) if len(parts) == 1 else f"{len(parts)} parts"
        head = f"{case} #{p['n']} f{p['frame']} -> {p.get('target')} | {lab_s}"
        if p.get("comment", "").strip(): head += " | " + p["comment"][:90]
        canvas = Image.new("RGB", (max(im.shape[1], 700), im.shape[0] + 18), "white")
        canvas.paste(Image.fromarray(im), (0, 18)); ImageDraw.Draw(canvas).text((2, 2), head, fill=(0, 0, 0))
        tiles.append(canvas)
    # sheets of tiles stacked, about 2400 px high each
    sheet, h, k = [], 0, 0
    def flush(sheet, k):
        W = max(t.width for t in sheet); H = sum(t.height + 6 for t in sheet)
        S = Image.new("RGB", (W, H), "white"); y = 0
        for t in sheet: S.paste(t, (0, y)); y += t.height + 6
        S.save(out / f"{case}_{k}.png")
    for t in tiles:
        if sheet and h + t.height > 2400:
            flush(sheet, k); k += 1; sheet, h = [], 0
        sheet.append(t); h += t.height + 6
    if sheet: flush(sheet, k)
    rows_all[case] = recs
    print(case, len(ps), "pins", flush=True)
(out / ("areas_" + "_".join(sys.argv[2:]) + ".json")).write_text(json.dumps(rows_all, indent=1))
