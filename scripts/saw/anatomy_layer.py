"""The anatomy layer per log for sawmills (docs/specs/SAWMILL_LAYERS.md). Run from the data repo, in a job.

    python anatomy_layer.py OUT_DIR CASE...

OUT_DIR/<case>.nii.gz, uint8, next to (never in) the 8-class labels:
  0 outside, 1 wood, 2 dry outer band (DRY_DIR/<case>.nii.gz value 2, where 9b found it), 3 inner bark (where
  visible), 4 outer bark (the released Bark label), 5 pith tube (PITH_R_MM round the pith line)
Precedence: outer bark > inner bark > pith > dry band > wood. Defects keep their labels in the 8-class map; this layer
says which tissue lies under them.
OUT_DIR/<case>.json: the inner bark per slab and sector (visible share, thickness), the layer's voxel counts.
Inner bark: slabs every STEP slices (`inner_bark.band`), a second pass pulled to the running median of the
neighbouring slabs; the visible flag smoothed along the log (running mean over 2 * VIS_HALF + 1 slabs >= 0.5); on a log
where it shows on INFER_MIN_SHARE of the slab columns, the gaps under bark are filled round the circumference
(`inferred`); thickness interpolated between slabs and painted per slice from that slice's own inner bark edge.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import inner_bark as ib  # noqa: E402
from wood_seg.analysis import sapwood as sw  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

SLAB = 5
STEP = 10
PRIOR_HALF = 4
VIS_HALF = 3
INFER_MIN_SHARE = 0.2     # a log whose inner bark shows on this share of its slab columns gets it filled in under bark
MIN_LOG_SHARE = 0.05      # below this share the log has no inner bark in the layer
PITH_R_MM = 3.0
UP_MM, DEPTH_MM = 6.0, 24.0
WOOD, DRY, INNER, OUTER, PITH = 1, 2, 3, 4, 5
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
DRY_DIR = Path(os.environ.get("DRY_DIR", "data/derived/dry_band/2026-11-26"))


def _running(a: np.ndarray, half: int, fn) -> np.ndarray:
    return np.stack([fn(a[max(0, i - half): i + half + 1], axis=0) for i in range(len(a))])


def inner_bark_slabs(ct, L, axis, sp):
    n = L.shape[axis]
    h = SLAB // 2
    zs, strips = [], []
    for z in range(h, n - h, STEP):
        Lz = np.asarray(slice_of(L, axis, z))
        if np.isin(Lz, sw.INSIDE).sum() < 20000 or (Lz == 7).any():
            continue
        g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        strips.append(sw.unwrap(g, Lz, sp, depth_mm=DEPTH_MM, up_mm=UP_MM, n_harm=ib.N_HARM))
        zs.append(z)
    if not zs:
        return [], None, None, None, None
    first = [ib.band(s) for s in strips]
    prior = _running(np.stack([b["foot"] for b in first]), PRIOR_HALF, np.median)
    bands = [ib.band(s, prior=p) for s, p in zip(strips, prior)]
    vis = _running(np.stack([b["visible"] for b in bands]).astype(float), VIS_HALF, np.mean) >= 0.5
    foot = _running(np.stack([b["foot"] for b in bands]), 1, np.median)
    T = np.where(vis, foot, 0.0)                                     # (slabs, N_COLS) thickness, 0 where not visible
    inferred = np.zeros(T.shape, bool)
    if vis.mean() < MIN_LOG_SHARE:
        # scattered bits on a log where the inner bark is not seen (dried on stored logs): a lifted bark's rim or the
        # dry band's edge, not phloem (DUB_14/16/36, 2026-11-29)
        T[:] = 0.0
        vis[:] = False
    elif vis.mean() >= INFER_MIN_SHARE:
        # the phloem is one continuous tissue under the bark: where it shows on much of the log, it lies under the bark
        # all round, visible or not (a bright side of the scan, strong rings under it). Fill the gaps under bark by
        # interpolating the thickness round the circumference (each slab; the log's median where a slab shows none).
        med = float(np.median(T[vis]))
        th = strips[0].theta
        for k, s in enumerate(strips):
            gap = ~vis[k] & s.has_bark
            if not gap.any():
                continue
            if vis[k].sum() >= 4:
                T[k, gap] = np.interp(th[gap], th[vis[k]], T[k, vis[k]], period=2 * np.pi)
            else:
                T[k, gap] = med
            inferred[k, gap] = True
    return zs, T, bands, strips, inferred


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L = lab.data
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = L.shape[axis]
    zs, T, bands, strips, inferred = inner_bark_slabs(ct, L, axis, sp)
    ch = pith_choice(case, PDIR)
    pith = np.load(ch["npz"])["line"].astype(float) if ch["npz"].exists() else None
    dry = None
    if (DRY_DIR / f"{case}.nii.gz").exists():
        dry = volumes.load(DRY_DIR / f"{case}.nii.gz").data
    vol = np.zeros(L.shape, np.uint8)
    zc = np.array(zs, float)
    for z in range(n):
        Lz = np.asarray(slice_of(L, axis, z))
        inside = np.isin(Lz, sw.INSIDE)
        out_z = np.zeros(Lz.shape, np.uint8)
        out_z[inside] = WOOD
        if dry is not None:
            out_z[inside & (np.asarray(slice_of(dry, axis, z)) == 2)] = DRY
        if pith is not None and np.isfinite(pith[z, 0]):
            yy, xx = np.ogrid[:Lz.shape[0], :Lz.shape[1]]
            tube = np.hypot((yy - pith[z, 0]) * sp[0], (xx - pith[z, 1]) * sp[1]) <= PITH_R_MM
            out_z[inside & tube] = PITH
        if len(zc) and inside.any():
            j = np.searchsorted(zc, z)
            if j == 0 or j == len(zc):
                tz = T[0] if j == 0 else T[-1]
            else:
                t = (z - zc[j - 1]) / (zc[j] - zc[j - 1])
                tz = (1 - t) * T[j - 1] + t * T[j]
            if tz.max() > 0:
                c, th, r_edge = sw.edge_radius(Lz, sp, n_harm=ib.N_HARM)
                band = sw.paint(Lz, sp, c, th, r_edge, tz) == 2
                out_z[band & inside] = INNER
        out_z[Lz == sw.BARK] = OUTER
        slice_of(vol, axis, z)[...] = out_z
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol, lab.affine), str(out / f"{case}.nii.gz"))
    counts = {int(v): int(c) for v, c in zip(*np.unique(vol, return_counts=True))}
    vox_cm3 = float(np.prod(zooms)) / 1000
    sect = np.array_split(np.arange(sw.N_COLS), 8)
    per_sector = []
    if T is not None:
        for i, cc in enumerate(sect):
            t = T[:, cc]
            v = t > 0
            per_sector.append({"sector": i, "visible_share": round(float(v.mean()), 3),
                               "thickness_median_mm": round(float(np.median(t[v])), 2) if v.any() else None})
    doc = {"case": case, "labels": str(lp), "release": str(_release()), "pith": ch["line"], "pith_ok": ch["pith_ok"],
           "dry_band": dry is not None, "values": {"1": "wood", "2": "dry outer band", "3": "inner bark",
                                                    "4": "outer bark", "5": "pith tube"},
           "volume_cm3": {str(k): round(c * vox_cm3, 1) for k, c in counts.items() if k},
           "inner_bark": {"slabs": len(zs),
                          "visible_share": round(float(((T > 0) & ~inferred).mean()), 3) if T is not None else 0,
                          "inferred_share": round(float(inferred.mean()), 3) if T is not None else 0,
                          "thickness_median_mm": round(float(np.median(T[T > 0])), 2) if T is not None and
                          (T > 0).any() else None, "per_sector": per_sector,
                          "per_slab": [{"z": int(z), "visible_share": round(float((T[k] > 0).mean()), 3)}
                                       for k, z in enumerate(zs)]}}
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    if T is not None:
        np.savez_compressed(out / f"{case}_inner_bark.npz", z=np.array(zs), theta=strips[0].theta,
                            T=T.astype(np.float32), inferred=inferred)
    print(case, doc["inner_bark"]["visible_share"], doc["inner_bark"]["thickness_median_mm"], doc["volume_cm3"],
          flush=True)
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
