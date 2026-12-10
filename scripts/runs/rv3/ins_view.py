"""Crops of the insect voxels added since 2026-10-26: the 5 largest added objects and 5 random added voxels per log.
Panels: CT | 26 Oct labels | 27 Oct labels with the added insect in yellow."""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

H = Path.home() / "rv3"
OUT = H / "diag"
OUT.mkdir(exist_ok=True)
COL = {2: (150, 80, 200), 3: (60, 170, 60), 4: (190, 130, 80), 5: (220, 40, 40), 6: (40, 120, 230)}
R, K = 40, 4                                   # half crop in voxels, upscale


def lab_rgb(g, lab, add=None):
    rgb = np.repeat(g[..., None], 3, axis=2).astype(np.float32)
    for c, col in COL.items():
        m = lab == c
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(col, np.float32)
    if add is not None:
        rgb[add] = (255, 230, 0)
    return rgb.astype(np.uint8)


for case in sys.argv[1:]:
    after = np.asarray(nib.load(f"data/annotation/cases/{case}/final/{case}.nii.gz").dataobj, np.uint8)
    before = np.asarray(nib.load(str(H / "final_before" / f"{case}.nii.gz")).dataobj, np.uint8)
    ct = np.asarray(nib.load(f"data/pseudo/images/{case}_0000.nii.gz").dataobj, np.int16)
    m = (after == 6) & (before != 6)
    lab, n = ndi.label(m, np.ones((3, 3, 3)))
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    picks = [("big", tuple(int(round(v)) for v in ndi.center_of_mass(lab == i))) for i in np.argsort(sz)[::-1][:5]]
    idx = np.flatnonzero(m.ravel(order="F"))
    rng = np.random.default_rng(0)
    for j in rng.choice(idx, 5, replace=False):
        picks.append(("rand", tuple(int(v) for v in np.unravel_index(j, m.shape, order="F"))))
    rows = []
    for kind, (x, y, z) in picks:
        x0, y0 = max(x - R, 0), max(y - R, 0)
        sl = (slice(x0, x0 + 2 * R), slice(y0, y0 + 2 * R), z)
        g = np.clip((ct[sl].astype(np.float32) + 1024) / 1238 * 255, 0, 255)
        b, a, ad = before[sl], after[sl], m[sl]
        panels = [np.repeat(g[..., None], 3, axis=2).astype(np.uint8), lab_rgb(g, b), lab_rgb(g, a, ad)]
        row = np.concatenate([np.pad(p, ((2, 2), (2, 2), (0, 0)), constant_values=255) for p in panels], axis=1)
        im = Image.fromarray(row).resize((row.shape[1] * K, row.shape[0] * K), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 520, 16], fill=(0, 0, 0))
        d.text((3, 2), f"{case} {kind} z{z} x{x} y{y} added {int(ad.sum())} vox in crop", fill=(255, 255, 0))
        rows.append(np.asarray(im))
    w = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows], axis=0)
    Image.fromarray(sheet).save(OUT / f"ins_{case}.png")
    print(case, "added", int(m.sum()), "objects", n, flush=True)
