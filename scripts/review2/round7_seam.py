"""Round 7: the author's new insect and crack lines along the bark/wood boundary (the seam). Per log, on the slices of the
new line drawings (release NEW_RELEASE), in the polar frame of `bark.refine` on the layer the author drew on:

python scripts/review2/round7_seam.py CASE[:LAYER_FILE] ...      (repo root, compute node)

One JSON line per case and target class: the drawn line voxels' depth relative to the layer's bark/wood boundary (mm,
+ = into the wood) and their grey relative to air (0) and wood (1, the median 16-22 mm under the surface); the share of
drawn voxels within SEAM_MM of the boundary; and, on the drawn columns and on all columns of those slices, the share
with a dark seam (grey < DARK on at least one row within SEAM_MM of the boundary).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P
from wood_seg.annotation import volumes
from wood_seg.annotation.bark import refine as R
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold

NEW = os.environ.get("NEW_RELEASE", "2026-11-18")
SEAM_MM = 1.5
DARK = 0.5


def _q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(x), 2) for x in np.percentile(v, [10, 25, 50, 75, 90])] if v.size else []


def main(spec):
    case, _, layer_file = spec.partition(":")
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(layer_file or R.layer_path(d / "bark"), np.uint8).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    lines = [p for p in P.load(case) if p.get("release") == NEW and p.get("target") in ("Insect damage", "Crack")
             and p.get("view", "x") == "x"]
    w16, w22, band = int(16 / R.DR), int(22 / R.DR), int(round(SEAM_MM / R.DR))
    for T in ("Insect damage", "Crack"):
        mine = [p for p in lines if p["target"] == T]
        if not mine:
            continue
        dep_mm, rel, near, cols_dark, all_dark, all_n = [], [], 0, [], 0, 0
        for z in sorted({int(p["z"]) for p in mine}):
            L = np.asarray(slice_of(layer, ax, z))
            got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
            if got is None:
                continue
            c, th, rs, dep, Pi, lay, surf = got
            wood = lay == R.WOOD
            fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
            ok = (fw > 0) & (surf >= 0)
            air = float(np.median(Pi[: max(int(surf[ok].min()) - 2, 1)])) if ok.any() else 0.0
            wd = np.array([np.median(Pi[s + w16:s + w22, j]) if s >= 0 and s + w22 < Pi.shape[0] else np.nan
                           for j, s in enumerate(surf.astype(int))])
            relP = (Pi - air) / (wd[None, :] - air)
            seam_dark = np.zeros(len(fw), bool)
            for j in np.flatnonzero(ok):
                seg = relP[max(fw[j] - band, 0):fw[j] + band + 1, j]
                seam_dark[j] = np.isfinite(seg).any() and np.nanmin(seg) < DARK
            all_dark += int(seam_dark[ok].sum())
            all_n += int(ok.sum())
            m = np.zeros(L.shape, bool)
            for p in mine:
                if int(p["z"]) != z:
                    continue
                for part in P.parts(p):
                    v = np.asarray(part["pts"], float).reshape(-1, 2)
                    seg = [v[:1]] + [a + (b - a) * (np.arange(1, int(max(abs(b - a).max(), 1)) + 1)[:, None]
                                                    / max(abs(b - a).max(), 1)) for a, b in zip(v[:-1], v[1:])]
                    w = np.rint(np.concatenate(seg)).astype(int)
                    keep = (w[:, 0] >= 0) & (w[:, 1] >= 0) & (w[:, 0] < L.shape[0]) & (w[:, 1] < L.shape[1])
                    m[w[keep, 0], w[keep, 1]] = True
            _, mp = R.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)
            r, j = np.nonzero(mp > 0)
            sel = ok[j]
            r, j = r[sel], j[sel]
            dd = (r - fw[j]) * R.DR
            dep_mm += list(dd)
            rel += list(relP[r, j])
            near += int((np.abs(dd) <= SEAM_MM).sum())
            cols_dark += list(seam_dark[np.unique(j)])
        n = len(dep_mm)
        print(json.dumps({"case": case, "target": T, "pins": len(mine), "polar_vox": n,
                          "depth_vs_boundary_mm": _q(dep_mm), "grey_rel": _q(rel),
                          "within_seam": round(near / max(n, 1), 3),
                          "drawn_cols_dark_seam": round(float(np.mean(cols_dark)) if cols_dark else float("nan"), 3),
                          "all_cols_dark_seam": round(all_dark / max(all_n, 1), 3)}), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
