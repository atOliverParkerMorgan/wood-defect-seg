"""Review images of a log's labels at full resolution, the CT beside the labels (round 11, 2026-12-13).

    python sheet.py LABELS.nii.gz CASE OUT_DIR [N_SECTIONS]      (cwd: the data repo; compute node)

Writes OUT_DIR/<case>/:
- s<z>.png: a cross-section, the CT on the left and the CT with the labels on the right (defect classes filled at
  low opacity and outlined, healthy wood left clear so the CT shows through, the log's outline in yellow). Ticks
  in voxels: rows are axis 0 (x), columns axis 1 (y); z is the slice index along the log.
- p<deg>.png: a plane along the log through its centre at that angle, the CT above the labels, z left to right,
  the distance from the axis up (s), ticks in voxels/slices; 1 px = 0.5 mm.
- index.json: the positions, the centre and the class volumes per section.
The point of the sheets is to judge boundaries and misses by eye, so nothing is smoothed and the CT is shown with
the log's own window.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

COL = {2: (255, 150, 0), 3: (190, 60, 255), 4: (150, 95, 40), 5: (255, 20, 20), 6: (0, 140, 255), 7: (128, 128, 128)}
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ignore"]
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 13)
except Exception:
    FONT = ImageFont.load_default()


def gray(ct, win):
    lo, hi = win
    return (np.clip((ct - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def overlay(ct8, lab, scale):
    """RGB of the CT with the labels: fills (alpha 0.28) and 1-px outlines of each defect class, the log outline."""
    g = np.repeat(np.repeat(ct8, scale, 0), scale, 1)
    L = np.repeat(np.repeat(lab, scale, 0), scale, 1)
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    for c, col in COL.items():
        m = L == c
        if not m.any():
            continue
        a = 0.28 if c != 7 else 0.5
        rgb[m] = rgb[m] * (1 - a) + np.array(col, np.float32) * a
        edge = m & ~ndi.binary_erosion(m, np.ones((3, 3), bool), border_value=0)
        rgb[edge] = col
    log = L != 0
    edge = log & ~ndi.binary_erosion(log, np.ones((3, 3), bool), border_value=0)
    rgb[edge] = (255, 255, 0)
    return rgb.clip(0, 255).astype(np.uint8)


def ticks(im, x0, y0, scale, r0, c0, nr, nc, step, lab_r="x", lab_c="y", pad=(0, 0)):
    """Tick labels on the top and left margins of a panel pasted at (x0, y0); r0/c0 the voxel of the panel's corner."""
    d = ImageDraw.Draw(im)
    for v in range((r0 // step + 1) * step, r0 + nr, step):
        y = y0 + (v - r0) * scale
        d.line([(x0 - 6, y), (x0, y)], fill=(0, 0, 0))
        d.text((x0 - 44, y - 7), f"{lab_r}{v}", fill=(0, 0, 0), font=FONT)
    for v in range((c0 // step + 1) * step, c0 + nc, step):
        x = x0 + (v - c0) * scale
        d.line([(x, y0 - 6), (x, y0)], fill=(0, 0, 0))
        d.text((x - 14, y0 - 20), f"{lab_c}{v}", fill=(0, 0, 0), font=FONT)


def section(C, L, z, win, title, max_px=760):
    c2, l2 = C[:, :, z].astype(np.float32), L[:, :, z]
    nz = np.argwhere((l2 != 0) & (l2 != 7))
    if len(nz) == 0:
        nz = np.argwhere(l2 != 0)
    (r0, c0), (r1, c1) = nz.min(0) - 8, nz.max(0) + 9
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, c2.shape[0]), min(c1, c2.shape[1])
    ct, lab = c2[r0:r1, c0:c1], l2[r0:r1, c0:c1]
    scale = max(1, min(3, max_px // max(ct.shape)))
    g = gray(ct, win)
    left = np.repeat(np.repeat(g, scale, 0), scale, 1)
    right = overlay(g, lab, scale)
    H, W = left.shape
    M = 50
    im = Image.new("RGB", (2 * W + 2 * M + 10, H + M + 10), "white")
    im.paste(Image.fromarray(left), (M, M))
    im.paste(Image.fromarray(right), (2 * M + W, M))
    for x0 in (M, 2 * M + W):
        ticks(im, x0, M, scale, r0, c0, lab.shape[0], lab.shape[1], 50)
    ImageDraw.Draw(im).text((M, 4), title, fill=(0, 0, 0), font=FONT)
    vols = {NAMES[k]: int(v) for k, v in enumerate(np.bincount(lab.ravel(), minlength=8)) if v}
    return im, vols


def plane(C, L, cx, cy, deg, R, zooms, win, title, mm_px=0.5):
    """The plane through (cx, cy) at angle deg (from axis 0 towards axis 1), s from -R to R voxels, all slices."""
    th = np.deg2rad(deg)
    nz = C.shape[2]
    ds = mm_px / zooms[0]
    dz = mm_px / zooms[2]
    s = np.arange(R, -R, -ds)
    z = np.arange(0, nz - 1, dz)
    S, Z = np.meshgrid(s, z, indexing="ij")
    X, Y = cx + S * np.cos(th), cy + S * np.sin(th)
    ok = (X >= 0) & (Y >= 0) & (X <= C.shape[0] - 1) & (Y <= C.shape[1] - 1)
    ct = ndi.map_coordinates(C, [X, Y, Z], order=1, mode="nearest", output=np.float32)
    lab = ndi.map_coordinates(L, [X, Y, Z], order=0, mode="nearest")
    ct[~ok], lab[~ok] = win[0], 0
    g = gray(ct, win)
    top = np.stack([g] * 3, -1)
    bot = overlay(g, lab, 1)
    H, W = g.shape
    M = 54
    im = Image.new("RGB", (W + M + 10, 2 * H + 2 * M + 10), "white")
    im.paste(Image.fromarray(top), (M, M))
    im.paste(Image.fromarray(bot), (M, 2 * M + H))
    d = ImageDraw.Draw(im)
    d.text((M, 4), title, fill=(0, 0, 0), font=FONT)
    for y0 in (M, 2 * M + H):
        for k in range(0, nz, 100):
            x = M + int(round(k / dz))
            d.line([(x, y0 - 6), (x, y0)], fill=(0, 0, 0))
            d.text((x - 12, y0 - 20), f"z{k}", fill=(0, 0, 0), font=FONT)
        for v in range(-int(R) // 50 * 50, int(R), 50):
            y = y0 + int(round((R - v) / ds))
            if 0 <= y - y0 < H:
                d.line([(M - 6, y), (M, y)], fill=(0, 0, 0))
                d.text((M - 46, y - 7), f"s{v}", fill=(0, 0, 0), font=FONT)
    return im


def load_case(lab_path, case):
    """(labels, CT float32, zooms, window): from the case's meta.json on the cluster, or on the laptop from a release
    seg.nrrd and the CT cache (env CT_DIR, files <case>_0000.nii.gz)."""
    import os
    mp = Path(f"data/annotation/cases/{case}/meta.json")
    if mp.exists() and "CT_DIR" not in os.environ:
        meta = json.loads(mp.read_text())
        assert int(meta["axis"]) == 2, meta["axis"]
        zooms = [float(z) for z in meta["zooms"]]
        win = [-1000.0, float(meta["window"][1])]
        ct = meta["ct"]
    else:
        zooms, win = None, [-1000.0, 300.0]
        ct = Path(os.environ["CT_DIR"]) / f"{case}_0000.nii.gz"
    if str(lab_path).endswith(".nrrd"):
        import nrrd
        L, h = nrrd.read(str(lab_path))
        L = np.asarray(L, np.uint8)
        zooms = zooms or [float(abs(h["space directions"][a][a])) for a in range(3)]
    else:
        v = volumes.load(lab_path, np.uint8)
        L, zooms = v.data, zooms or list(v.zooms)
    C = np.asarray(volumes.load(ct).data)           # int16 as stored: the laptop has little RAM
    assert C.shape == L.shape, (C.shape, L.shape)
    return L, C, zooms, win


def main(lab_path, case, out_dir, n=10):
    out = Path(out_dir) / case
    out.mkdir(parents=True, exist_ok=True)
    L, C, zooms, win = load_case(lab_path, case)
    valid = np.flatnonzero(((L != 0) & (L != 7)).any(axis=(0, 1)))
    z0, z1 = int(valid.min()), int(valid.max())
    zs = np.linspace(z0 + 6, z1 - 6, int(n)).round().astype(int)
    idx = {"case": case, "zooms": zooms, "valid": [z0, z1], "sections": {}, "planes": {}}
    for z in zs:
        im, vols = section(C, L, int(z), win, f"{case} z={z} (of {L.shape[2]}; valid {z0}-{z1})  rows x, cols y")
        im.save(out / f"s{z:04d}.png", optimize=True)
        idx["sections"][int(z)] = vols
    log = (L != 0) & (L != 7)
    cx, cy = [float(np.median(v)) for v in np.nonzero(log[:, :, z0:z1 + 1:20])[:2]]
    R = float(np.sqrt(log[:, :, (z0 + z1) // 2].sum() / np.pi)) + 12
    for deg in (0, 45, 90, 135):
        im = plane(C, L, cx, cy, deg, R, zooms, win, f"{case} plane {deg} deg through ({cx:.0f}, {cy:.0f}); "
                   f"s>0 towards x+cos, y+sin; 1 px = 0.5 mm")
        im.save(out / f"p{deg:03d}.png", optimize=True)
        idx["planes"][deg] = {"cx": cx, "cy": cy, "R": R}
    (out / "index.json").write_text(json.dumps(idx, indent=1))
    print("done", case, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(a) for a in sys.argv[4:5]))
