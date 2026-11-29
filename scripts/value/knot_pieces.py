"""7.2: what are the many small knot pieces? Sheets of real crops (docs/specs/VALUE_7_12.md). Run in a job.

    python knot_pieces.py sheet|pairs OUT_DIR PITH_DIR CASE...

Per case: the knot instances (`knots.instances`, on the refined pith line from PITH_DIR/<case>_pith.npz when there),
their rows (OUT_DIR/<case>.json) and two sheets OUT_DIR/<case>_pieces_{0,1}.png of 12 pieces each, stratified by size
(most of them under 20 mm). Per piece: the radial plane through the pith at the piece's azimuth (r up, z across; red =
this piece, yellow = other knots, cyan = rot) over the piece's own stretch of the log +-60 mm, and the cross-section at
its middle slice. `pairs` draws the merge candidates (`knots.merge_candidates`) instead, OUT_DIR/<case>_pairs_<k>.png.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.analysis.knot_views import radial_plane, section_crop  # noqa: E402
from wood_seg.analysis.pith import pith_line  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

N_SHOW = 24
SEED = 0


def load_pith(pdir: Path, case, ct, L, zooms, axis):
    from pith_check import pith_choice

    f = pith_choice(case, pdir)["npz"]
    if f.exists():
        return np.load(f)["line"].astype(float), "refined"
    return pith_line(ct, L, zooms, axis), "voted"


def pick(rows, n=N_SHOW, seed=SEED):
    rng = np.random.default_rng(seed)
    if os.environ.get("KIND"):                     # only pieces of one kind (knots.kind), as many as fit
        grp = [r for r in rows if r["kind"] == os.environ["KIND"]]
        return sorted([grp[i] for i in rng.choice(len(grp), min(n, len(grp)), replace=False)],
                      key=lambda r: r["d_max_mm"]) if grp else []
    small = [r for r in rows if r["d_max_mm"] < 10]
    mid = [r for r in rows if 10 <= r["d_max_mm"] < 20]
    big = [r for r in rows if r["d_max_mm"] >= 20]
    out = []
    for grp, k in ((small, 10), (mid, 8), (big, 6)):
        if grp:
            out += [grp[i] for i in rng.choice(len(grp), min(k, len(grp)), replace=False)]
    return sorted(out, key=lambda r: r["d_max_mm"])[:n]


def one(case, out: Path, pdir: Path, mode: str = "sheet"):
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L = lab.data
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    p, src = load_pith(pdir, case, ct, L, zooms, axis)
    inst, n = knots.instances(L, p, zooms, axis)
    rows = knots.measure(L, inst, n, p, zooms, axis)
    objs = ndi.find_objects(inst)
    for r in rows:                                    # the piece's middle slice and in-plane centroid
        sl = objs[r["knot"] - 1]
        idx = np.argwhere(inst[sl] == r["knot"]) + np.array([s.start for s in sl])
        r["z_mid"] = int(np.median(idx[:, axis]))
        r["z_span"] = [int(idx[:, axis].min()), int(idx[:, axis].max())]
        other = [k for k in range(3) if k != axis]
        r["centre"] = [float(np.median(idx[:, other[0]])), float(np.median(idx[:, other[1]]))]
    pairs = knots.merge_candidates(rows)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("knot", "trace", "along_log", "speck")}
    (out / f"{case}.json").write_text(json.dumps({"case": case, "pith": src, "n": n, "kinds": kinds,
                                                  "merge_candidates": pairs, "knots": rows}, indent=1))
    if mode == "sheet":
        show = pick(rows)
        for sheet in range(2):
            part = show[sheet * 12:(sheet + 1) * 12]
            if part:
                _sheet(case, part, ct, L, inst, p, zooms, axis, out / f"{case}_pieces_{sheet}.png")
    else:
        R = {r["knot"]: r for r in rows}
        for sheet in range(0, len(pairs), 12):
            _pairs(case, [(R[a], R[b], g) for a, b, g in pairs[sheet:sheet + 12]], ct, L, inst, p, zooms, axis,
                   out / f"{case}_pairs_{sheet // 12}.png")
    print(case, src, n, "pieces", kinds, len(pairs), "merge candidates", flush=True)


def _pairs(case, part, ct, L, inst, p, zooms, axis, path):
    """Each merge candidate on the radial plane at the pair's azimuth: inner piece red, outer magenta, others yellow."""
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    za = float(zooms[axis])
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    fig, ax = plt.subplots(4, 6, figsize=(26, 17), gridspec_kw={"height_ratios": [1.3, 1, 1.3, 1]})
    for k, (a, b, g) in enumerate(part):
        a_pl, a_cs = ax[2 * (k // 6), k % 6], ax[2 * (k // 6) + 1, k % 6]
        t1, t2 = np.radians(a["az_out_deg"]), np.radians(b["az_in_deg"])
        az = float(np.degrees(np.arctan2(np.sin(t1) + np.sin(t2), np.cos(t1) + np.cos(t2))) % 360)
        m = int(30 / za)
        z0 = min(a["z_span"][0], b["z_span"][0]) - m
        z1 = max(a["z_span"][1], b["z_span"][1]) + m
        rmax = min(b["r_out_mm"] + 20, 260)
        rr, gimg = radial_plane(ct, p, axis, zooms, az, z0, z1, rmax, half_width=1)
        _, I = radial_plane(inst, p, axis, zooms, az, z0, z1, rmax, order=0, half_width=4)
        lo, hi = np.percentile(gimg[gimg != 0], [2, 99.5]) if (gimg != 0).any() else (-900, 300)
        ext = [max(z0, 0) * za, max(z0, 0) * za + gimg.shape[1] * za, 0, rr[-1]]
        a_pl.imshow(gimg, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=ext, aspect="auto")
        for msk, col in ((I == a["knot"], "r"), (I == b["knot"], "m"),
                         ((I > 0) & (I != a["knot"]) & (I != b["knot"]), "y")):
            if msk.any():
                a_pl.contour(msk.astype(float), [0.5], colors=col, linewidths=0.8, origin="lower", extent=ext)
        a_pl.set_title(f"#{a['knot']} ({a['kind']}, d {a['d_max_mm']}) -> #{b['knot']} ({b['kind']}, d "
                       f"{b['d_max_mm']}); daz {g['daz']} gap {g['gap_mm']} dz {g['dz_mm']}", fontsize=7)
        a_pl.set_xlabel("z (mm)", fontsize=7)
        zc = int(round((a["z_out_mm"] + b["z_in_mm"]) / 2 / za))
        rc = (a["r_out_mm"] + b["r_in_mm"]) / 2
        cy = p[zc, 0] + rc * np.sin(np.radians(az)) / sp[0]
        cx = p[zc, 1] + rc * np.cos(np.radians(az)) / sp[1]
        h = int(35 / sp[0])
        c, _ = section_crop(ct, axis, zc, (cy, cx), h)
        ci, _ = section_crop(inst, axis, zc, (cy, cx), h)
        a_cs.imshow(c, cmap="gray", vmin=lo, vmax=hi)
        for msk, col in ((ci == a["knot"], "r"), (ci == b["knot"], "m")):
            if msk.any():
                a_cs.contour(msk.astype(float), [0.5], colors=col, linewidths=0.8)
        a_cs.set_title(f"slice {zc} at the gap (70 mm crop)", fontsize=8)
        a_cs.axis("off")
    for a_ in ax.ravel():
        if not a_.has_data():
            a_.axis("off")
    fig.suptitle(f"{case}: merge candidates (inner red, outer magenta, other knots yellow)")
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)


def _sheet(case, part, ct, L, inst, p, zooms, axis, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    za = float(zooms[axis])
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    fig, ax = plt.subplots(4, 6, figsize=(26, 17), gridspec_kw={"height_ratios": [1.3, 1, 1.3, 1]})
    for k, r in enumerate(part):
        a_pl, a_cs = ax[2 * (k // 6), k % 6], ax[2 * (k // 6) + 1, k % 6]
        m = int(60 / za)
        z0, z1 = r["z_span"][0] - m, r["z_span"][1] + m
        rmax = min(r["r_out_mm"] + 25, 260)
        rr, g = radial_plane(ct, p, axis, zooms, r["azimuth_deg"], z0, z1, rmax, half_width=1)
        _, I = radial_plane(inst, p, axis, zooms, r["azimuth_deg"], z0, z1, rmax, order=0, half_width=3)
        _, R = radial_plane(L, p, axis, zooms, r["azimuth_deg"], z0, z1, rmax, order=0)
        lo, hi = np.percentile(g[g != 0], [2, 99.5]) if (g != 0).any() else (-900, 300)
        ext = [max(z0, 0) * za, max(z0, 0) * za + g.shape[1] * za, 0, rr[-1]]
        a_pl.imshow(g, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=ext, aspect="auto")
        for msk, col in ((I == r["knot"], "r"), ((I > 0) & (I != r["knot"]), "y"), (R == 3, "c")):
            if msk.any():
                a_pl.contour(msk.astype(float), [0.5], colors=col, linewidths=0.8, origin="lower", extent=ext)
        a_pl.set_title(f"#{r['knot']} {r['kind']} d {r['d_max_mm']} mm, r {r['r_in_mm']}-{r['r_out_mm']}, incl "
                       f"{r['inclination_deg']}, az {r['azimuth_deg']}", fontsize=8)
        a_pl.set_xlabel("z (mm)", fontsize=7)
        a_pl.set_ylabel("r from pith (mm)", fontsize=7)
        h = int(40 / sp[0])
        c, (y0, x0) = section_crop(ct, axis, r["z_mid"], r["centre"], h)
        ci, _ = section_crop(inst, axis, r["z_mid"], r["centre"], h)
        a_cs.imshow(c, cmap="gray", vmin=lo, vmax=hi)
        for msk, col in ((ci == r["knot"], "r"), ((ci > 0) & (ci != r["knot"]), "y")):
            if msk.any():
                a_cs.contour(msk.astype(float), [0.5], colors=col, linewidths=0.8)
        z = r["z_mid"]
        if 0 <= p[z, 1] - x0 < 2 * h and 0 <= p[z, 0] - y0 < 2 * h:
            a_cs.plot(p[z, 1] - x0, p[z, 0] - y0, "c+", ms=10)
        a_cs.set_title(f"slice {z} (80 mm crop)", fontsize=8)
        a_cs.axis("off")
    for a in ax[:, :].ravel():
        if not a.has_data():
            a.axis("off")
    fig.suptitle(f"{case}: knot pieces on the radial plane at their azimuth (red this piece, yellow other knots, "
                 f"cyan rot) and at their middle slice")
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in ("sheet", "pairs"):
        raise SystemExit(__doc__)
    out, pdir = Path(sys.argv[2]), Path(sys.argv[3])
    for c in sys.argv[4:]:
        one(c, out, pdir, mode)
