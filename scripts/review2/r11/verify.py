"""Zoomed crops at review candidates (round 11): cross-section and radial plane through each point, CT | labels.

    python verify.py LABELS CASE OUT_DIR SPEC [SPEC ...]      (laptop: CT_DIR=...; labels .seg.nrrd or .nii.gz)

SPEC is "x,y,z" (volume voxels) or "pDEG:z:s" (a point on a sheet's plane view: plane angle, slice, signed distance
from the axis in voxels, as sheet.py's ticks), optionally followed by "@half_mm" for the crop size (default 30). The
centre of the planes is the one sheet.py used (its index.json beside OUT_DIR/../sheets, or the log's median centre).
Writes OUT_DIR/<case>_<x>_<y>_<z>.png and prints the point and the labels in a 5 mm ball around it.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet import FONT, NAMES, gray, load_case, overlay  # noqa: E402


def centre(L, case):
    p = Path(os.environ.get("SHEETS", "")) / case / "index.json"
    if p.exists():
        d = json.loads(p.read_text())["planes"]
        v = next(iter(d.values()))
        return v["cx"], v["cy"]
    log = (L != 0) & (L != 7)
    x, y = np.nonzero(log[:, :, ::20].any(axis=2))
    return float(np.median(x)), float(np.median(y))


def crop(C, L, x, y, z, cx, cy, zooms, win, half_mm, title):
    h = int(half_mm / zooms[0])
    sc = max(2, min(5, 330 // (2 * h)))
    sl = (slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h), z)
    ct, lab = C[sl].astype(np.float32), L[sl]
    g = gray(ct, win)
    left = np.repeat(np.repeat(g, sc, 0), sc, 1)
    right = overlay(g, lab, sc)
    th = np.arctan2(y - cy, x - cx) if (x, y) != (cx, cy) else 0.0
    r0 = float(np.hypot(x - cx, y - cy))
    s = np.arange(r0 + h, r0 - h, -0.5)
    hz = int(2 * half_mm / zooms[2])
    zz = np.arange(max(z - hz, 0), min(z + hz, C.shape[2] - 1), 0.5 * zooms[0] / zooms[2])
    S, Z = np.meshgrid(s, zz, indexing="ij")
    X, Y = cx + S * np.cos(th), cy + S * np.sin(th)
    pc = ndi.map_coordinates(C, [X, Y, Z], order=1, mode="nearest", output=np.float32)
    pl = ndi.map_coordinates(L, [X, Y, Z], order=0, mode="nearest")
    pg = gray(pc, win)
    k = max(1, min(3, 700 // max(pg.shape[1], 1)))
    ptop = np.repeat(np.repeat(pg, k, 0), k, 1)
    pbot = overlay(pg, pl, k)
    H1, W1 = left.shape
    H2, W2 = ptop.shape
    W = max(2 * W1 + 30, W2 + 20)
    im = Image.new("RGB", (W, H1 + 2 * H2 + 100), "white")
    im.paste(Image.fromarray(left), (10, 25))
    im.paste(Image.fromarray(right), (W1 + 20, 25))
    im.paste(Image.fromarray(np.stack([ptop] * 3, -1)), (10, H1 + 70))
    im.paste(Image.fromarray(pbot), (10, H1 + H2 + 80))
    d = ImageDraw.Draw(im)
    d.text((10, 4), title, fill=(0, 0, 0), font=FONT)
    d.text((10, H1 + 30), f"radial plane {np.rad2deg(th) % 360:.0f} deg through the point: up = outwards "
           f"(s {r0 + h:.0f} at top to {r0 - h:.0f}), z {int(zz[0])}-{int(zz[-1])} left to right; CT above labels",
           fill=(0, 0, 0), font=FONT)
    d.text((10, H1 + 48), f"section: rows x {sl[0].start}-{sl[0].stop}, cols y {sl[1].start}-{sl[1].stop}; "
           f"{sc} px/voxel; cyan cross = the point", fill=(0, 0, 0), font=FONT)
    for x0 in (10, W1 + 20):
        px, py = x0 + (y - sl[1].start) * sc + sc // 2, 25 + (x - sl[0].start) * sc + sc // 2
        d.line([(px - 8, py), (px - 3, py)], fill=(0, 255, 255))
        d.line([(px + 3, py), (px + 8, py)], fill=(0, 255, 255))
        d.line([(px, py - 8), (px, py - 3)], fill=(0, 255, 255))
        d.line([(px, py + 3), (px, py + 8)], fill=(0, 255, 255))
    for y0 in (H1 + 70, H1 + H2 + 80):
        pz = 10 + int(round((z - zz[0]) / (zz[1] - zz[0]))) * k
        ps = y0 + int(round((r0 + h - r0) / 0.5)) * k
        d.line([(pz - 8, ps), (pz - 3, ps)], fill=(0, 255, 255))
        d.line([(pz + 3, ps), (pz + 8, ps)], fill=(0, 255, 255))
    return im


def main(lab_path, case, out_dir, *specs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L, C, zooms, win = load_case(lab_path, case)
    cx, cy = centre(L, case)
    for sp in specs:
        half = 30.0
        if "@" in sp:
            sp, hs = sp.split("@")
            half = float(hs)
        if sp.startswith("p"):
            a, z, s = sp[1:].split(":")
            th = np.deg2rad(float(a))
            z, s = int(z), float(s)
            x, y = int(round(cx + s * np.cos(th))), int(round(cy + s * np.sin(th)))
        else:
            x, y, z = (int(v) for v in sp.split(","))
        r = int(np.ceil(5 / zooms[0]))
        b = L[max(x - r, 0):x + r + 1, max(y - r, 0):y + r + 1, max(z - r, 0):z + r + 1]
        cnt = {NAMES[k]: int(v) for k, v in enumerate(np.bincount(b.ravel(), minlength=8)) if v}
        t = f"{case} ({x}, {y}, {z}) from {sp}; label {NAMES[L[x, y, z]]}; 5 mm around: {cnt}"
        print(t, flush=True)
        crop(C, L, x, y, z, cx, cy, zooms, win, half, t).save(out / f"{case}_{x}_{y}_{z}.png", optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
