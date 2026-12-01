"""Where along the log and around it the labels have bark: a map per log and the holes in it.

python scripts/review2/bark_coverage.py LABELS_DIR OUT_DIR CASE [CASE ...]    (cwd: the data repo, compute node)

Per slice inside the valid range and per degree around the log's centre (the centroid of its material on that slice),
the ray from the centre finds the outermost labelled material; the angle "has bark" when Bark lies within the outer
OUTER_MM of the ray. Writes OUT_DIR/<case>.npz (cov: slices x 360, 1 bark, 0 no bark, 255 no material; z0) and
OUT_DIR/<case>.png (z down, angle across), and OUT_DIR/<case>.json with the holes: connected runs of "no bark" whose
own angles have bark on at least HOLE_SUPPORT of the slices within WIN_MM on one side along the log and on at least
HOLE_OTHER on the other (bark on both sides, missing in between: what a per-slice failure looks like; DUB_18's split
sections come and go along the log, z 1278-1521, so the stricter "both sides 80 %" test missed them), and the islands
(bark where the same window has none). Debarked stretches that stay bare along the log are not holes. Per slice also
the share of the circumference with bark (`share`), and the slices where it drops below SLICE_DROP of the median of
the slices around (`drops`).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of

OUTER_MM = 6.0
WIN_MM = 20.0
HOLE_SUPPORT = 0.8
HOLE_OTHER = 0.5
SLICE_DROP = 0.8
MIN_HOLE_DEG = 10
R_MAX_MM = 260.0


def coverage(lab: np.ndarray, axis: int, zooms, z0: int, z1: int, n_ang: int = 360):
    inpl = [zooms[i] for i in range(3) if i != axis]
    px = float(min(inpl))
    step = 0.5 * px
    r = np.arange(0, R_MAX_MM, step)
    th = np.deg2rad(np.arange(n_ang) * 360.0 / n_ang)
    nh = int(round(OUTER_MM / step))
    out = np.full((z1 - z0, n_ang), 255, np.uint8)
    for k, z in enumerate(range(z0, z1)):
        sl = np.asarray(slice_of(lab, axis, z))
        mat = (sl > 0) & (sl != 7)
        if mat.sum() < 100:
            continue
        cy, cx = np.argwhere(mat).mean(axis=0)
        yy = np.rint(cy + np.outer(np.sin(th), r) / inpl[0]).astype(int)
        xx = np.rint(cx + np.outer(np.cos(th), r) / inpl[1]).astype(int)
        ok = (yy >= 0) & (yy < sl.shape[0]) & (xx >= 0) & (xx < sl.shape[1])
        v = np.zeros(yy.shape, np.uint8)
        v[ok] = sl[yy[ok], xx[ok]]
        m = (v > 0) & (v != 7)
        has = m.any(axis=1)
        last = m.shape[1] - 1 - np.argmax(m[:, ::-1], axis=1)
        idx = np.arange(m.shape[1])[None, :]
        win = (idx <= last[:, None]) & (idx > (last[:, None] - nh))
        bark = ((v == 4) & win).any(axis=1)
        out[k] = np.where(has, bark.astype(np.uint8), 255)
    return out


def holes(cov: np.ndarray, slice_mm: float):
    w = max(1, int(round(WIN_MM / slice_mm)))
    b = (cov == 1).astype(np.float32)
    valid = (cov != 255).astype(np.float32)
    # bark share before and after each slice, per angle (exclusive windows)
    cb = np.cumsum(np.vstack([np.zeros((1, b.shape[1])), b]), axis=0)
    cv = np.cumsum(np.vstack([np.zeros((1, b.shape[1])), valid]), axis=0)
    n = b.shape[0]
    i = np.arange(n)
    lo = np.clip(i - w, 0, n)
    hi = np.clip(i + 1 + w, 0, n)
    before = (cb[i] - cb[lo]) / np.maximum(cv[i] - cv[lo], 1)
    after = (cb[hi] - cb[i + 1]) / np.maximum(cv[hi] - cv[i + 1], 1)
    nb = (cv[i] - cv[lo]) >= w // 2
    na = (cv[hi] - cv[i + 1]) >= w // 2
    hi_, lo_ = np.maximum(before, after), np.minimum(before, after)
    hole = (cov == 0) & (hi_ >= HOLE_SUPPORT) & (lo_ >= HOLE_OTHER) & nb & na
    island = (cov == 1) & (before <= 1 - HOLE_SUPPORT) & (after <= 1 - HOLE_SUPPORT) & nb & na
    res = {}
    for name, m in (("holes", hole), ("islands", island)):
        # wrap around in angle: label on a tiled copy
        t = np.hstack([m, m])
        lab, k = ndi.label(t, np.ones((3, 3), bool))
        items = []
        seen = set()
        for o_i, o in enumerate(ndi.find_objects(lab), 1):
            if o is None:
                continue
            a0, a1 = o[1].start, o[1].stop
            if a0 >= m.shape[1]:
                continue
            key = (o[0].start, a0 % m.shape[1])
            if key in seen:
                continue
            seen.add(key)
            sub = lab[o] == o_i
            deg = int(sub.any(axis=0).sum())
            if deg < MIN_HOLE_DEG:
                continue
            items.append({"z": [int(o[0].start), int(o[0].stop)], "deg": [int(a0 % 360), int((a1 - 1) % 360)],
                          "n_deg": deg, "cells": int(sub.sum())})
        items.sort(key=lambda d: -d["cells"])
        res[name] = items
    return res


def main():
    labels_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for case in sys.argv[3:]:
        root = Path("data/annotation/cases") / case
        vol = volumes.load(labels_dir / f"{case}.nii.gz", np.uint8)
        if (root / "meta.json").exists():
            axis = int(json.loads((root / "meta.json").read_text())["axis"])
            vr = json.loads((root / "valid_range.json").read_text())
            z0, z1 = int(vr["start"]), int(vr["end"])
        else:                                   # a gold part: the whole crop
            axis = volumes.infer_log_axis(vol.data.shape, vol.zooms)
            z0, z1 = 0, vol.data.shape[axis]
        cov = coverage(vol.data, axis, vol.zooms, z0, z1)
        slice_mm = float(vol.zooms[axis])
        h = holes(cov, slice_mm)
        h["case"], h["z0"], h["z1"] = case, z0, z1
        h["bark_share"] = round(float((cov == 1).sum() / max((cov != 255).sum(), 1)), 3)
        h["hole_cells"] = int(sum(x["cells"] for x in h["holes"]))
        share = (cov == 1).sum(1) / np.maximum((cov != 255).sum(1), 1)
        med = np.array([np.median(share[max(i - 50, 0): i + 51]) for i in range(len(share))])
        h["drops"] = [int(z0 + i) for i in np.flatnonzero(share < SLICE_DROP * med)]
        h["island_cells"] = int(sum(x["cells"] for x in h["islands"]))
        np.savez_compressed(out / f"{case}.npz", cov=cov, z0=z0)
        (out / f"{case}.json").write_text(json.dumps(h, indent=1))
        try:
            from PIL import Image

            rgb = np.zeros(cov.shape + (3,), np.uint8)
            rgb[cov == 1] = (40, 190, 220)
            rgb[cov == 0] = (90, 70, 50)
            hm = np.zeros(cov.shape, bool)
            for x in h["holes"]:
                a0, a1 = x["deg"]
                cols = np.arange(a0, a1 + 1) if a1 >= a0 else np.r_[np.arange(a0, 360), np.arange(0, a1 + 1)]
                hm[x["z"][0]:x["z"][1], cols] = True
            rgb[hm & (cov == 0)] = (230, 40, 40)
            Image.fromarray(rgb).resize((720, cov.shape[0])).save(out / f"{case}.png")
        except Exception as e:  # noqa: BLE001
            print("png failed", case, e, file=sys.stderr)
        print(case, "bark", h["bark_share"], "holes", len(h["holes"]), h["hole_cells"], "islands",
              len(h["islands"]), h["island_cells"], flush=True)


if __name__ == "__main__":
    main()
