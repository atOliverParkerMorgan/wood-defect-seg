"""7.1: check the pith line (docs/specs/VALUE_7_12.md). Run from the data repo, in a job.

    python pith_check.py OUT_DIR CASE...

Per case: the pith line by gradient voting (`pith.pith_line`) moved onto the ring centres (`pith.refine_line`: on every
8th slice the sharpest angular-mean rings within 8 mm, then a running median). The check: how far the single ring
centres lie from the smoothed line (residual), and the share of estimates with sharper rings than at the voted point.
Writes OUT_DIR/<case>.json (pith_ok and one record per estimate), OUT_DIR/<case>_pith.npz (voted and refined line per
slice, in-plane voxel indices) and OUT_DIR/<case>.png (6 cross-sections, two curved planes along the log).

Where the check fails, the fallback (`pith.fallback_line`, refined the same way) goes next to it as
OUT_DIR/<case>_fallback{.json,_pith.npz,.png}; the first line is kept. Which line a log uses is an eye check of both
sheets (configs/rulings/pith.json, `pith_choice`): the check's residuals measure a line against its own ring centres, so
a line that jumps between stems can score better than a right one. `--fallback` runs only the fallback.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis.pith import fallback_line, pith_line, refine_line  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

RES_MED_MM = 2.0         # a log's pith is trusted when single ring centres lie this close to the line (median)
RES_P90_MM = 5.0
MIN_USED = 0.7           # and most estimates found sharper rings than at the voted point
MAX_OUTLIERS = 0.15      # and few estimates were dropped as spikes
CROP_MM = 70.0


RULINGS = Path(__file__).resolve().parents[2] / "configs" / "rulings" / "pith.json"


def pith_choice(case: str, pdir: Path) -> dict:
    """The pith line a log uses: the ruling's (configs/rulings/pith.json {"cases": {case: {"line": "voted" |
    "fallback", "pith_ok": bool, "note": ...}}}) when there is one, else the first line and the automatic check."""
    rul = json.loads(RULINGS.read_text()).get("cases", {}).get(case) if RULINGS.exists() else None
    which = (rul or {}).get("line", "voted")
    stem = f"{case}_fallback" if which == "fallback" else case
    j, npz = pdir / f"{stem}.json", pdir / f"{stem}_pith.npz"
    auto = json.loads(j.read_text())["pith_ok"] if j.exists() else None
    return {"npz": npz, "line": which, "pith_ok": rul["pith_ok"] if rul else auto,
            "pith_ok_from": "ruling" if rul else "auto", "pith_ok_auto": auto}


def _write(out: Path, stem: str, doc, voted, line, pic):
    np.savez_compressed(out / f"{stem}_pith.npz", voted=voted.astype(np.float32), line=line.astype(np.float32))
    (out / f"{stem}.json").write_text(json.dumps(doc, indent=1))
    _picture(*pic, voted, line, doc["records"], out / f"{stem}.png")


def one(case: str, out: Path, fallback_only: bool = False) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(lab.data.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    n = lab.data.shape[axis]
    out.mkdir(parents=True, exist_ok=True)
    pic = (case, ct, lab.data, axis, sp, zooms)
    head = {"case": case, "axis": int(axis), "n_slices": int(n)}
    if fallback_only:
        doc = json.loads((out / f"{case}.json").read_text())
    else:
        voted = pith_line(ct, lab.data, zooms, axis)
        line, recs = refine_line(ct, lab.data, zooms, axis, voted)
        doc = {**head, "seed": "voted", **_stats(recs), "records": recs}
        _write(out, case, doc, voted, line, pic)
        print(case, "voted", {k: v for k, v in doc.items() if k != "records"}, flush=True)
    if fallback_only or not doc["pith_ok"]:
        # the tracked fallback: the sharpest rings anywhere, followed along the log, then the same refinement
        fb, fb_recs = fallback_line(ct, lab.data, zooms, axis)
        if not np.isnan(fb).all():
            line2, recs2 = refine_line(ct, lab.data, zooms, axis, fb)
            doc2 = {**head, "seed": "fallback", **_stats(recs2), "records": recs2, "path": fb_recs}
            _write(out, f"{case}_fallback", doc2, fb, line2, pic)
            print(case, "fallback", {k: v for k, v in doc2.items() if k not in ("records", "path")}, flush=True)
    return doc


def _stats(recs) -> dict:
    """The check over the estimates the line kept (`refine_line` drops short spikes as outliers): residual median and
    p90, the share with sharper rings than at the seed, and the outlier share."""
    out_share = float(np.mean([r.get("outlier", False) for r in recs])) if recs else 0.0
    recs = [r for r in recs if not r.get("outlier", False)]
    res = np.array([r["residual_mm"] for r in recs if r.get("residual_mm") is not None], float)
    off = np.array([r["offset_mm"] for r in recs if r["used"]], float)
    used = float(np.mean([r["used"] for r in recs])) if recs else 0.0
    return {"estimates": len(recs), "used_share": round(used, 3), "outlier_share": round(out_share, 3),
            "residual_median_mm": round(float(np.median(res)), 2) if res.size else None,
            "residual_p90_mm": round(float(np.percentile(res, 90)), 2) if res.size else None,
            "voted_to_rings_median_mm": round(float(np.median(off)), 2) if off.size else None,
            "pith_ok": bool(res.size and np.median(res) <= RES_MED_MM and np.percentile(res, 90) <= RES_P90_MM
                            and used >= MIN_USED and out_share <= MAX_OUTLIERS)}


def _picture(case, ct, L, axis, sp, zooms, voted, line, recs, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    good = [r for r in recs if r["ring"] is not None]
    show = [good[i] for i in np.linspace(0, len(good) - 1, 6).round().astype(int)] if len(good) >= 6 else good
    fig, ax = plt.subplots(2, 4, figsize=(22, 11), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    h = [int(CROP_MM / s) for s in sp]
    for a, r in zip([ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]], show):
        z = r["z"]
        g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(z - 3, z + 4)], axis=0)
        py, px = line[z]
        y0, x0 = max(int(py) - h[0], 0), max(int(px) - h[1], 0)
        crop = g[y0: int(py) + h[0], x0: int(px) + h[1]]
        lo, hi = np.nanpercentile(crop, [2, 99.5])
        a.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
        a.plot(voted[z, 1] - x0, voted[z, 0] - y0, "c+", ms=14, mew=1.5)
        a.plot(r["ring"][1] - x0, r["ring"][0] - y0, "rx", ms=10, mew=1.5)
        a.plot(px - x0, py - y0, "yo", ms=9, mfc="none", mew=1.5)
        t = np.linspace(0, 2 * np.pi, 100)
        a.plot(px - x0 + 5 / sp[1] * np.cos(t), py - y0 + 5 / sp[0] * np.sin(t), "y:", lw=0.7)
        a.set_title(f"z={z}: + voted, x rings here, o line; residual {r.get('residual_mm')} mm (circle 5 mm)",
                    fontsize=8)
        a.axis("off")
    n = L.shape[axis]
    zz = np.arange(n)
    ok = ~np.isnan(line[:, 0])
    other = [d for d in range(3) if d != axis]
    for a, k in ((ax[0, 3], 1), (ax[1, 3], 0)):
        # a curved plane along the log through the pith line: at each slice, the line through the pith along axis k
        img = np.full((n, ct.shape[other[k]]), np.nan, np.float32)
        for z in zz[ok]:
            s = np.asarray(slice_of(ct, axis, int(z)), np.float32)
            j = int(round(line[z, 1 - k]))
            img[z] = s[j, :] if k == 1 else s[:, j]
        img = np.where(np.isnan(img), np.nanmedian(img), img)
        c = int(np.nanmedian(line[:, k]))
        span = int(CROP_MM / sp[k])
        lo_c = max(c - span, 0)
        sub = img[:, lo_c: c + span]
        lo, hi = np.nanpercentile(sub, [2, 99.5])
        a.imshow(sub.T, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
        a.plot(zz, voted[:, k] - lo_c, "c-", lw=0.8)
        a.plot(zz, line[:, k] - lo_c, "y-", lw=1)
        keep = [r for r in good if not r.get("outlier")]
        drop = [r for r in good if r.get("outlier")]
        a.plot([r["z"] for r in keep], [r["ring"][k] - lo_c for r in keep], "r.", ms=3)
        if drop:
            a.plot([r["z"] for r in drop], [r["ring"][k] - lo_c for r in drop], "b.", ms=4)
        a.set_title(f"along the log through the pith (axis {k}): cyan seed, yellow line, red ring centres, blue dropped",
                    fontsize=8)
        a.set_xlabel("slice")
    fig.suptitle(case)
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


if __name__ == "__main__":
    args = sys.argv[1:]
    fb_only = args[0] == "--fallback"
    out = Path(args[1 if fb_only else 0])
    for c in args[2 if fb_only else 1:]:
        one(c, out, fb_only)
