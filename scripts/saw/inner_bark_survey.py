"""Where is the inner bark (living phloem) visible, how thick, and how much of it is labelled Knot? A survey on real
logs (docs/specs/SAWMILL_LAYERS.md). Run from the data repo, in a job.

    python inner_bark_survey.py OUT_DIR CASE...

Per case: slabs of SLAB slices every STEP slices (no label 7) unwrapped below the inner bark edge; per slab
`inner_bark.band`. Writes OUT_DIR/<case>.json (per slab and overall: visible share, thickness, contrast, the label mix
inside the visible band) and OUT_DIR/<case>.png (three slabs: the strip with the band's foot, green where visible).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import inner_bark as ib  # noqa: E402
from wood_seg.analysis import sapwood as sw  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

SLAB = 5
STEP = 60
UP_MM, DEPTH_MM = 6.0, 24.0


def label_strip(L: np.ndarray, s: "sw.Strip", sp) -> np.ndarray:
    R = np.clip(s.r_edge[None, :] - s.depth[:, None], 0, None)
    yy = (s.centre[0] + R * np.sin(s.theta)[None, :]) / sp[0]
    xx = (s.centre[1] + R * np.cos(s.theta)[None, :]) / sp[1]
    return ndi.map_coordinates(L, [yy, xx], order=0, cval=0)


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
    rows, keep = [], []
    for z in range(STEP // 2, n - h, STEP):
        Lz = np.asarray(slice_of(L, axis, z))
        if (Lz == 7).any() or np.isin(Lz, sw.INSIDE).sum() < 20000:
            continue
        g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        s = sw.unwrap(g, Lz, sp, depth_mm=DEPTH_MM, up_mm=UP_MM, n_harm=ib.N_HARM)
        b = ib.band(s)
        ls = label_strip(Lz, s, sp)
        t = ib.thickness(b)
        inband = (s.depth[:, None] >= 0) & (s.depth[:, None] < t[None, :])
        zone = (s.depth[:, None] >= 0) & (s.depth[:, None] < 5.0)
        mix = {int(c): int(np.sum(inband & (ls == c))) for c in range(8) if np.any(inband & (ls == c))}
        zmix = {int(c): int(np.sum(zone & (ls == c))) for c in range(8) if np.any(zone & (ls == c))}
        vis = b["visible"]
        rows.append({"z": int(z), "visible_share": round(float(vis.mean()), 3),
                     "thickness_mm": round(float(np.median(b["foot"][vis])), 2) if vis.any() else None,
                     "contrast": round(float(np.nanmedian(b["contrast"][vis])), 2) if vis.any() else None,
                     "contrast_all": round(float(np.nanmedian(b["contrast"])), 2),
                     "hu_above_minus_below": round(float(np.nanmedian((b["grey_above"] - b["grey_below"])[vis])), 1)
                     if vis.any() else None,
                     "labels_in_band": mix, "labels_0_5mm": zmix})
        keep.append((z, s, b, ls))
    vs = np.array([r["visible_share"] for r in rows]) if rows else np.zeros(0)
    th = [r["thickness_mm"] for r in rows if r["thickness_mm"] is not None]
    knot_band = sum(r["labels_in_band"].get(2, 0) for r in rows)
    vox_band = sum(sum(r["labels_in_band"].values()) for r in rows)
    doc = {"case": case, "labels": str(lp), "release": str(_release()), "slabs": len(rows),
           "visible_share_median": round(float(np.median(vs)), 3) if len(vs) else None,
           "visible_share_mean": round(float(np.mean(vs)), 3) if len(vs) else None,
           "thickness_median_mm": round(float(np.median(th)), 2) if th else None,
           "knot_share_in_band": round(knot_band / vox_band, 4) if vox_band else None,
           "per_slab": rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    if keep:
        _sheet(case, [keep[i] for i in np.linspace(0, len(keep) - 1, min(3, len(keep))).round().astype(int)],
               doc, out / f"{case}.png")
    print(case, {k: doc[k] for k in ("slabs", "visible_share_median", "thickness_median_mm", "knot_share_in_band")},
          flush=True)
    return doc


def _sheet(case, items, doc, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    fig, ax = plt.subplots(len(items), 1, figsize=(24, 3.2 * len(items)))
    ax = np.atleast_1d(ax)
    for a, (z, s, b, ls) in zip(ax, items):
        g = s.grey
        lo, hi = np.nanpercentile(g[np.isfinite(g) & (g > -700)], [1, 99.5])
        a.imshow(np.where(np.isfinite(g), g, lo), cmap="gray", vmin=lo, vmax=hi, aspect="auto",
                 extent=[0, 360, s.depth[-1], s.depth[0]])
        deg = np.degrees(s.theta)
        f = np.where(b["visible"], b["foot"], np.nan)
        a.plot(deg, f, "g-", lw=1.2)
        a.plot(deg, np.where(b["visible"], np.nan, b["foot"]), "r:", lw=0.8)
        a.axhline(0, color="c", lw=0.6)
        if (ls == 2).any():
            a.contour(deg, s.depth, (ls == 2).astype(float), [0.5], colors="orange", linewidths=0.6)
        a.set_title(f"{case} z={z}: visible {b['visible'].mean():.2f}; green = inner bark foot (visible), red dotted "
                    f"= not visible, cyan = released bark edge, orange = Knot labels", fontsize=9)
        a.set_ylabel("mm below the edge")
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
