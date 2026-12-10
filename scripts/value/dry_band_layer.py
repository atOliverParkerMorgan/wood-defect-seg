"""9b, as decided on 2026-11-27: the dry outer band on the dark-band logs (docs/specs/VALUE_7_12.md, item 9). Run from the
data repo, in a job.

    python dry_band_layer.py OUT_DIR CASE...

On DUB_14/16/17/18/22/23/36/40 a darker band lies under the bark. Its foot is a clear grey step 13-17 mm below the
inner bark edge, but it holds only 3-7 rings (oak sapwood: 10-30), is nearly equally wide on all eight logs, and no
further step lies 25-95 mm deep. So it is read as the dried outer part of the sapwood (a storage effect), not the
heartwood/sapwood boundary, which this CT does not show. The user chose to keep it under that name (no approval page).

Per case, next to (never in) the 8-class labels:
  OUT_DIR/<case>.nii.gz   uint8: 0 outside what lies under the bark layer (bark, background, label 7), 1 wood below the
                          band, 2 the dry outer band
  OUT_DIR/<case>.json     band width per sector (mm), mean, rings in the band (counted, and the width over the ring
                          spacing just under it), step strength, per slab
  OUT_DIR/<case>.npz      per slab: the band's depth and step per angle, sector profiles
  OUT_DIR/<case>.png      per sector the grey profile along the log with the band's foot, and one slab unwrapped
Slabs of SLAB slices every STEP slices (no label 7, enough wood) are unwrapped below the inner bark edge
(`sapwood.unwrap`); per slab the band's foot is the cheapest closed path through the step map (`sapwood.boundary`); a
second pass pulls each slab to the running median of its neighbours (PRIOR_HALF slabs each way). Between slabs the
depth is interpolated; each slice is painted from its own inner bark edge (`sapwood.paint`). SAP_SEARCH="lo:hi" (mm)
and SAP_DEPTH_MM change the search range, as for the search for a deeper step.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import sapwood as sw  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

SLAB = 11
STEP = 20                 # 8 mm at 0.4 mm
PRIOR_HALF = 3
MIN_INSIDE = 20000
DEPTH_MM = float(os.environ.get("SAP_DEPTH_MM", 80.0))
SEARCH = tuple(float(v) for v in os.environ["SAP_SEARCH"].split(":")) if os.environ.get("SAP_SEARCH") else sw.SEARCH_MM
STRIP_SLABS = 3           # unwrapped slabs kept for the page
INTERPRETATION = ("the foot of the darker band under the bark: probably the dried outer part of the sapwood (3-7 rings; "
                  "oak sapwood is 10-30), not the heartwood/sapwood boundary, which this CT does not show")
BELOW_MM = 30.0           # the ring spacing is counted over this much wood under the band


def slab_centres(L: np.ndarray, axis: int):
    h = SLAB // 2
    out = []
    for z in range(h, L.shape[axis] - h, STEP):
        sl = np.asarray(slice_of(L, axis, z))
        if (sl == 7).any() or np.isin(sl, sw.INSIDE).sum() < MIN_INSIDE:
            continue
        out.append(z)
    return out


def _running_median(a: np.ndarray, half: int) -> np.ndarray:
    return np.stack([np.median(a[max(0, i - half): i + half + 1], axis=0) for i in range(len(a))])


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L = lab.data
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = L.shape[axis]
    h = SLAB // 2
    zs = slab_centres(L, axis)
    strips = []
    for z in zs:
        g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        strips.append(sw.unwrap(g, np.asarray(slice_of(L, axis, z)), sp, depth_mm=DEPTH_MM))
    d0 = np.stack([sw.boundary(s, search=SEARCH)[0] for s in strips])
    prior = _running_median(d0, PRIOR_HALF)
    res = [sw.boundary(s, prior=p, search=SEARCH) for s, p in zip(strips, prior)]
    D = _running_median(np.stack([r[0] for r in res]), 1)              # (slabs, N_COLS) mm
    Z = np.stack([r[1] for r in res])
    prof = np.stack([sw.sector_profiles(s) for s in strips])          # (slabs, N_SECT, rows)
    depth = strips[0].depth
    theta = strips[0].theta

    # paint every slice from its own bark edge, the depth interpolated between slabs
    vol = np.zeros(L.shape, np.uint8)
    zc = np.array(zs, float)
    for z in range(n):
        Lz = np.asarray(slice_of(L, axis, z))
        if not np.isin(Lz, sw.INSIDE).any():
            continue
        j = np.searchsorted(zc, z)
        if j == 0 or j == len(zc):
            dz = D[0] if j == 0 else D[-1]
        else:
            t = (z - zc[j - 1]) / (zc[j] - zc[j - 1])
            dz = (1 - t) * D[j - 1] + t * D[j]
        c, th, r_edge = sw.edge_radius(Lz, sp)
        slice_of(vol, axis, z)[...] = sw.paint(Lz, sp, c, th, r_edge, dz)
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol, lab.affine), str(out / f"{case}.nii.gz"))

    # summary
    sect_cols = np.array_split(np.arange(sw.N_COLS), sw.N_SECT)
    sectors = []
    for i, cc in enumerate(sect_cols):
        w = np.median(D[:, cc], axis=1)                                 # per slab
        rings = [sw.count_rings(depth, prof[k, i], float(w[k])) for k in range(len(zs))]
        rings = [r for r in rings if r is not None]
        below = [sw.count_rings(depth, prof[k, i], float(w[k]) + BELOW_MM, float(w[k])) for k in range(len(zs))]
        below = [b for b in below if b]
        spacing = BELOW_MM / float(np.median(below)) if below else None     # ring spacing just under the boundary
        sectors.append({"sector": i, "deg": [round(float(np.degrees(theta[cc[0]])), 1),
                                             round(float(np.degrees(theta[cc[-1]])), 1)],
                        "width_median_mm": round(float(np.median(w)), 1),
                        "width_iqr_mm": [round(float(v), 1) for v in np.percentile(w, [25, 75])],
                        "step_median_z": round(float(np.nanmedian(Z[:, cc])), 2),
                        "rings_median": float(np.median(rings)) if rings else None,
                        "ring_spacing_below_mm": round(spacing, 2) if spacing else None,
                        "rings_from_spacing": round(float(np.median(w)) / spacing, 1) if spacing else None})
    inside = int(np.count_nonzero(vol))
    doc = {"case": case, "layer": "dry outer band", "values": {"0": "outside", "1": "wood below the band",
                                                                "2": "dry outer band"},
           "interpretation": INTERPRETATION,
           "labels": str(lp), "release": str(_release()), "slabs": len(zs), "slab_slices": SLAB,
           "slab_step": STEP, "width_mean_mm": round(float(D.mean()), 1),
           "width_median_mm": round(float(np.median(D)), 1),
           "width_p10_p90_mm": [round(float(v), 1) for v in np.percentile(D, [10, 90])],
           "visible_share": round(float(np.mean(Z <= -2.0)), 3),
           "band_share_of_inside": round(float(np.count_nonzero(vol == 2)) / max(inside, 1), 3),
           "sectors": sectors,
           "per_slab": [{"z": int(z), "width_median_mm": round(float(np.median(D[k])), 1),
                         "step_median_z": round(float(np.nanmedian(Z[k])), 2)} for k, z in enumerate(zs)]}
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    keep = np.linspace(0, len(zs) - 1, STRIP_SLABS + 2)[1:-1].round().astype(int)
    np.savez_compressed(out / f"{case}.npz", z=np.array(zs), depth=depth, theta=theta, D=D.astype(np.float32),
                        Z=Z.astype(np.float32), prof=prof.astype(np.float32), strip_k=keep,
                        strip_grey=np.stack([strips[k].grey for k in keep]).astype(np.float32),
                        strip_wood=np.stack([strips[k].wood for k in keep]))
    _sheet(case, zs, float(zooms[axis]), depth, theta, D, prof, strips[keep[len(keep) // 2]], keep[len(keep) // 2],
           doc, out / f"{case}.png")
    print(case, {k: doc[k] for k in ("slabs", "width_median_mm", "width_p10_p90_mm", "visible_share",
                                    "band_share_of_inside")}, flush=True)
    return doc


def _sheet(case, zs, za, depth, theta, D, prof, s, k, doc, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.1])
    rows = depth <= max(70.0, SEARCH[1] + 10)
    sect_cols = np.array_split(np.arange(sw.N_COLS), sw.N_SECT)
    zmm = np.array(zs) * za
    for i, cc in enumerate(sect_cols):
        a = fig.add_subplot(gs[i // 4, i % 4])
        img = prof[:, i, :][:, rows].T                                 # depth down, slabs across
        lo, hi = np.nanpercentile(img, [2, 98]) if np.isfinite(img).any() else (0, 1)
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest",
                 extent=[zmm[0], zmm[-1], depth[rows][-1], depth[rows][0]])
        a.plot(zmm, np.median(D[:, cc], axis=1), "y-", lw=1.2)
        sct = doc["sectors"][i]
        a.set_title(f"sector {i} ({sct['deg'][0]:.0f}-{sct['deg'][1]:.0f} deg): width {sct['width_median_mm']} mm, "
                    f"step {sct['step_median_z']}, rings ~{sct['rings_median']}", fontsize=9)
        a.set_ylabel("mm below the inner bark edge", fontsize=8)
        a.set_xlabel("along the log (mm)", fontsize=8)
    a = fig.add_subplot(gs[2, :])
    r = s.depth <= max(70.0, SEARCH[1] + 10)
    g = np.where(s.wood, s.grey, np.nan)[r]
    lo, hi = np.nanpercentile(g, [2, 98])
    a.imshow(np.where(np.isfinite(g), g, lo), cmap="gray", vmin=lo, vmax=hi, aspect="auto",
             extent=[0, 360, s.depth[r][-1], s.depth[r][0]])
    a.plot(np.degrees(theta), D[k], "y-", lw=1)
    a.set_title(f"slab at slice {zs[k]} unwrapped below the inner bark edge (angle across), yellow = boundary",
                fontsize=9)
    fig.suptitle(f"{case}: foot of the dry outer band (yellow); median width {doc['width_median_mm']} mm, "
                 f"visible share {doc['visible_share']}")
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
