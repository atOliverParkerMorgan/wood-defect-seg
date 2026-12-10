"""Contact sheet of matched end faces (scripts/saw/stem_match.py): each pair aligned as the matcher found it, the two
CT faces side by side with knots (orange) and cracks (red), and a red/cyan overlay (grey where they agree).

    python stem_sheet.py FACES_DIR PAIRS_CSV OUT_JPG FACE1:FACE2 ...     (faces as DUB_2:b)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from wood_seg.analysis import stem_match as sm

PX = 300        # panel size
HALF_MM = 175.0  # half the field of view


def centred(img: np.ndarray, lab: np.ndarray, sp, order: int) -> np.ndarray:
    """img resampled to PX x PX round the section's centroid (HALF_MM each way)."""
    m = ndi.binary_fill_holes((lab > 0) & (lab != 7))
    cy, cx = ndi.center_of_mass(m)
    g = np.linspace(-HALF_MM, HALF_MM, PX)
    yy, xx = np.meshgrid(cy + g / sp[0], cx + g / sp[1], indexing="ij")
    return ndi.map_coordinates(img.astype(np.float32), [yy, xx], order=order, cval=-1000 if order else 0)


def turned(a: np.ndarray, mirror: bool, shift: int, order: int) -> np.ndarray:
    if mirror:
        a = a[::-1]
    return ndi.rotate(a, -shift, reshape=False, order=order, cval=float(a.min()))


def gray(ct: np.ndarray) -> np.ndarray:
    return np.clip((ct + 900) / 1200 * 255, 0, 255).astype(np.uint8)


def panel(ct: np.ndarray, lab: np.ndarray) -> Image.Image:
    g = gray(ct)
    rgb = np.stack([g, g, g], -1).astype(np.float32)
    for c, col in ((2, (255, 150, 0)), (5, (255, 0, 0))):
        m = lab == c
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(col)
    return Image.fromarray(rgb.astype(np.uint8))


def main(faces: Path, pairs_csv: Path, out: Path, wanted: list) -> None:
    P = {}
    for r in csv.DictReader(open(pairs_csv)):
        P[(r["face1"], r["face2"])] = r
        P[(r["face2"], r["face1"])] = None                    # only the stored direction is valid
    tiles = []
    for w in wanted:
        f1, f2 = w.split("+")
        r = P.get((f1, f2))
        if r is None:
            f1, f2 = f2, f1
            r = P[(f1, f2)]
        mirror, shift = r["mirror"] == "True", int(r["shift_deg"])
        # compare(F[face1], F[face2]) turned face2 onto face1
        (c1, e1), (c2, e2) = f1.split(":"), f2.split(":")
        d1, d2 = np.load(faces / f"{c1}.npz"), np.load(faces / f"{c2}.npz")
        ct1 = centred(d1[f"ct_{e1}"][0], d1[f"lab_{e1}"][0], d1["sp"], 1)
        lb1 = centred(d1[f"lab_{e1}"][0], d1[f"lab_{e1}"][0], d1["sp"], 0).astype(np.uint8)
        ct2 = turned(centred(d2[f"ct_{e2}"][0], d2[f"lab_{e2}"][0], d2["sp"], 1), mirror, shift, 1)
        lb2 = turned(centred(d2[f"lab_{e2}"][0], d2[f"lab_{e2}"][0], d2["sp"], 0), mirror, shift, 0).astype(np.uint8)
        g1, g2 = gray(ct1), gray(ct2)
        ana = Image.fromarray(np.stack([g1, g2, g2], -1))
        tile = Image.new("RGB", (3 * PX + 20, PX + 34), (255, 255, 255))
        tile.paste(panel(ct1, lb1), (0, 34))
        tile.paste(panel(ct2, lb2), (PX + 10, 34))
        tile.paste(ana, (2 * PX + 20, 34))
        ImageDraw.Draw(tile).text((4, 4), f"{f1}  |  {f2} {'mirrored, ' if mirror else ''}turned {shift} deg   "
                                          f"rms {r['outline_rms_mm']} mm  corr {r['outline_corr']}  pith {r['pith_mm']} mm"
                                          f"  knot {r['knot_corr']}  crack {r['crack_corr']}", fill=(0, 0, 0))
        tiles.append(tile)
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height + 8 for t in tiles)), (255, 255, 255))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height + 8
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    print("written", out, sheet.size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
