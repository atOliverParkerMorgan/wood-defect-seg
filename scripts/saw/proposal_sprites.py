"""Frames for a proposal's inspection page (scripts/saw/proposal_page.html): every cross-section in the given ranges,
cropped as in the job's views, packed 16 to an image. Local, light.

    python proposal_sprites.py CT RELEASE PROPOSED CHANGES VIEWS_NPZ OUT_DIR Z0-Z1 [Z0-Z1 ...]

Writes OUT_DIR/ct_<k>.jpg (CT), rel_<k>.png, prop_<k>.png (labels as transparent palette images), chg_<k>.png
(1 = becomes Wood yellow, 5 = becomes Crack pink), long_*.{jpg,png} (the plane along the log from VIEWS_NPZ) and
frames.json (slices, changed voxels per slice, sizes, spacing).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

PER = 16          # frames per sprite, 4 x 4
COLS = 4
WL = (-900.0, 300.0)
ALPHA = 150
# the release .seg.nrrd colours, so the page looks like Slicer
PAL = {2: (174, 60, 29), 3: (153, 242, 107), 4: (38, 114, 129), 5: (222, 137, 84), 6: (63, 19, 205), 7: (128, 128, 128)}
CHG = {1: (255, 235, 0), 5: (255, 30, 160)}


def gray(a):
    return np.clip((a.astype(np.float32) - WL[0]) / (WL[1] - WL[0]) * 255, 0, 255).astype(np.uint8)


def pal_png(lab: np.ndarray, pal: dict, alpha: int) -> Image.Image:
    im = Image.fromarray(lab.astype(np.uint8), "P")
    p = [0] * 768
    tr = bytearray(256)
    for k, c in pal.items():
        p[3 * k:3 * k + 3] = c
        tr[k] = alpha
    im.putpalette(p)
    im.info["transparency"] = bytes(tr)
    return im


def sheet(tiles, mode, size):
    rows = (len(tiles) + COLS - 1) // COLS
    s = Image.new(mode, (COLS * size, rows * size), 0 if mode == "P" else (0, 0, 0))
    if mode == "P":
        s.putpalette(tiles[0].getpalette())
        s.info["transparency"] = tiles[0].info["transparency"]
    for i, t in enumerate(tiles):
        s.paste(t, ((i % COLS) * size, (i // COLS) * size))
    return s


def main(ct_p, rel_p, prop_p, chg_p, views_p, out: Path, ranges) -> None:
    v = np.load(views_p)
    y0, x0, size = (int(x) for x in v["crop"])
    ct = nib.load(ct_p)
    R, P, C = (np.asarray(nib.load(p).dataobj) for p in (rel_p, prop_p, chg_p))
    assert ct.shape == R.shape, (ct.shape, R.shape)
    CT = np.asarray(ct.dataobj)
    zs = []
    for r in ranges:
        a, b = (int(x) for x in r.split("-"))
        zs += list(range(a, b + 1))
    out.mkdir(parents=True, exist_ok=True)
    crop = (slice(y0, y0 + size), slice(x0, x0 + size))
    nchg = [int(C[crop + (z,)].astype(bool).sum()) for z in zs]
    for k in range(0, len(zs), PER):
        part = zs[k:k + PER]
        sheet([Image.fromarray(gray(CT[crop + (z,)])).convert("RGB") for z in part], "RGB", size) \
            .save(out / f"ct_{k // PER}.jpg", quality=68)
        for name, vol, pal, al in (("rel", R, PAL, ALPHA), ("prop", P, PAL, ALPHA), ("chg", C, CHG, 235)):
            sheet([pal_png(vol[crop + (z,)], pal, al) for z in part], "P", size).save(out / f"{name}_{k // PER}.png",
                                                                                     optimize=True)
    # the plane along the log, from the job's views
    Image.fromarray(v["long_ct"]).convert("RGB").save(out / "long_ct.jpg", quality=85)
    pal_png(v["long_lab"], PAL, ALPHA).save(out / "long_rel.png", optimize=True)
    pal_png(v["long_prop"], PAL, ALPHA).save(out / "long_prop.png", optimize=True)
    diff = np.where(v["long_prop"] != v["long_lab"], v["long_prop"], 0)
    pal_png(diff, CHG, 235).save(out / "long_chg.png", optimize=True)
    zooms = [float(x) for x in ct.header.get_zooms()[:3]]
    doc = {"z": zs, "changed": nchg, "per": PER, "cols": COLS, "size": size, "crop": [y0, x0],
           "px_mm": zooms[0], "slice_mm": zooms[2],
           "long": {"z0": int(v["long_z"][0]), "z1": int(v["long_z"][-1]), "rows": int(v["long_ct"].shape[0]),
                    "cols": int(v["long_ct"].shape[1])}}
    (out / "frames.json").write_text(json.dumps(doc))
    print("frames", len(zs), "sprites", (len(zs) + PER - 1) // PER, "changed frames", sum(n > 0 for n in nchg))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4], Path(a[5]), a[6:])
