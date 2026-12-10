"""7.4: images and the sample for the knot spot-check page (docs/specs/VALUE_7_12.md). Run from the data repo, in a job.

    python knot_spot.py KNOT_DIR PITH_DIR OUT_DIR [N_PER_STRATUM]

Samples knots from KNOT_DIR/<log>.csv (the 31 logs, not the gold parts), N_PER_STRATUM (default 10) per diameter
stratum (<10, 10-20, 20-40, >=40 mm), fixed seed, shown in a random order. Per knot one JPEG OUT_DIR/img/<id>.jpg of
2 x 2 panels of PANEL px: top row with outlines (this knot red, other knots yellow), bottom row the same CT without;
left the cross-section at the knot's largest section (SECTION_MM square round it), right the plane through the pith
line at the knot's azimuth (r from the pith up, z along the log across). OUT_DIR/knots.json is what the page reads (no
kind, no measurements: the answers stay blind); OUT_DIR/key.json holds each sampled knot's row and its log's revision.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis.knot_views import radial_plane  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

PANEL = 320
SECTION_MM = 100.0
STRATA = ((0, 10), (10, 20), (20, 40), (40, 1e9))
SEED = 20261127
RED, YELLOW = (235, 60, 50), (240, 200, 40)


def sample(kdir: Path, per: int):
    rows = []
    for f in sorted(kdir.glob("DUB_*.csv")):
        rev = json.loads(f.with_suffix(".json").read_text())["revision"]
        for r in csv.DictReader(open(f)):
            r.update(case=f.stem, rev=rev)
            rows.append(r)
    rng = np.random.default_rng(SEED)
    out = []
    for lo, hi in STRATA:
        grp = [r for r in rows if lo <= float(r["d_max_mm"]) < hi]
        out += [grp[i] for i in rng.choice(len(grp), min(per, len(grp)), replace=False)]
    order = rng.permutation(len(out))
    return [out[i] for i in order], len(rows)


def _grey(img, lo, hi):
    return np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def _resize(a, shape, order):
    z = (shape[0] / a.shape[0], shape[1] / a.shape[1])
    return ndi.zoom(a.astype(np.float32), z, order=order, mode="nearest")[:shape[0], :shape[1]]


def _outline(rgb, mask, col):
    edge = mask & ~ndi.binary_erosion(mask)
    edge = ndi.binary_dilation(edge) if mask.sum() > 30 else edge
    rgb[edge] = col


def panels(ct, inst, boxes, p, axis, zooms, r):
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    za = float(zooms[axis])
    k = int(r["knot"])
    # cross-section: the knot's largest section
    box = boxes[k - 1]
    sub = np.asarray(inst[box]) == k
    per_z = sub.sum(axis=tuple(d for d in range(3) if d != axis))
    z = box[axis].start + int(np.argmax(per_z))
    I = np.asarray(slice_of(inst, axis, z))
    ys, xs = np.nonzero(I == k)
    cy, cx = ys.mean(), xs.mean()
    h = [int(SECTION_MM / 2 / s) for s in sp]
    y0, x0 = int(cy) - h[0], int(cx) - h[1]
    C = np.asarray(slice_of(ct, axis, z), np.float32)
    pad = lambda a, v: np.pad(a, ((h[0], h[0]), (h[1], h[1])), constant_values=v)
    Cc = pad(C, -1000)[y0 + h[0]: y0 + 3 * h[0], x0 + h[1]: x0 + 3 * h[1]]
    Ic = pad(I, 0)[y0 + h[0]: y0 + 3 * h[0], x0 + h[1]: x0 + 3 * h[1]]
    lo, hi = np.percentile(Cc[Cc > -700], [1, 99.5]) if (Cc > -700).sum() > 100 else (-900, 400)
    sec = _resize(Cc, (PANEL, PANEL), 1)
    seci = _resize(Ic, (PANEL, PANEL), 0).round().astype(np.int64)
    # the plane along the knot: r from 0 to past its outer end, z over its span and some context, about square in mm
    r_out = float(r["r_out_mm"])
    rmax = max(r_out + 25.0, 60.0)
    zs = np.nonzero(per_z)[0] + box[axis].start
    zc = (zs.min() + zs.max()) / 2
    half = max(rmax, (zs.max() - zs.min()) * za + 60.0) / 2
    z0, z1 = int(zc - half / za), int(zc + half / za)
    az = float(r["azimuth_deg"])
    _, G = radial_plane(ct, p, axis, zooms, az, z0, z1, rmax, half_width=1)
    _, J = radial_plane(inst, p, axis, zooms, az, z0, z1, rmax, order=0, half_width=3)
    pl = _resize(G[::-1], (PANEL, PANEL), 1)              # r up
    pli = _resize(J[::-1], (PANEL, PANEL), 0).round().astype(np.int64)
    tiles = []
    for with_lines in (True, False):
        row = []
        for g, ii in ((sec, seci), (pl, pli)):
            rgb = np.repeat(_grey(g, lo, hi)[..., None], 3, axis=2)
            if with_lines:
                _outline(rgb, (ii > 0) & (ii != k), YELLOW)
                _outline(rgb, ii == k, RED)
            row.append(rgb)
        tiles.append(np.concatenate(row, axis=1))
    meta = {"slice": int(z), "plane_r_mm": round(rmax, 1), "plane_z_mm": round((z1 - z0) * za, 1),
            "section_mm": SECTION_MM}
    return np.concatenate(tiles, axis=0), meta


def main(kdir: Path, pdir: Path, out: Path, per: int):
    picks, n_all = sample(kdir, per)
    (out / "img").mkdir(parents=True, exist_ok=True)
    cache = {}
    items, key = [], []
    for i, r in enumerate(picks, 1):
        c = r["case"]
        if c not in cache:
            cache.clear()
            lab = volumes.load(kdir / f"{c}.nii.gz")
            lp, cp = paths(c)
            zooms = volumes.load(lp).zooms
            axis = volumes.infer_log_axis(lab.data.shape, zooms)
            cache[c] = (volumes.load(cp).data, lab.data, ndi.find_objects(lab.data),
                        np.load(pith_choice(c, pdir)["npz"])["line"].astype(float), axis, zooms)
        ct, inst, boxes, p, axis, zooms = cache[c]
        img, meta = panels(ct, inst, boxes, p, axis, zooms, r)
        kid = f"K{i:02d}"
        Image.fromarray(img).save(out / "img" / f"{kid}.jpg", quality=88)
        items.append({"id": kid, "case": c, "knot": int(r["knot"]), "rev": r["rev"], "sprite": f"img/{kid}.jpg", **meta})
        key.append({"id": kid, **r, **meta})
        print(kid, c, r["knot"], r["kind"], r["d_max_mm"], flush=True)
    (out / "knots.json").write_text(json.dumps({"panel": PANEL, "n_pool": n_all, "knots": items}, indent=1))
    (out / "key.json").write_text(json.dumps(key, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10)
