"""Phase 2.1: knots as objects on real volumes (src/wood_seg/analysis/knots.py). Run from the data repo, in a job.

    python knot_table.py log OUT_DIR CASE...            # the 31 logs of RELEASE (env, default release 2026-11-20)
    python knot_table.py compare OUT.json PRED_DIR REF_DIR CASE...   # a model's knots against the reference's

`log` writes OUT_DIR/<case>.json (the pith line every 50 slices, one row per knot) and OUT_DIR/<case>.png (three
cross-sections with the pith and the knot instances, and the knots' unwrapped map: azimuth across, z down).
`compare` computes the pith once from the reference (labels + CT) and matches the instances of both.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from wood_seg.analysis import knots
from wood_seg.analysis.pith import pith_line
from wood_seg.annotation import volumes

REL = Path(os.environ.get("RELEASE", "data/release/final_labels_2026-11-20"))
J = dict(indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def ct_path(case: str) -> Path:
    if "_part" in case:
        return Path("data/raw/images") / f"{case}_0000.nii.gz"
    return Path(json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())["ct"])


def one_log(case: str, out: Path) -> dict:
    lab = volumes.load(REL / "logs" / f"{case}.nii.gz", np.uint8)
    ct = volumes.load(ct_path(case)).data
    zooms = tuple(float(z) for z in lab.zooms)
    axis = volumes.infer_log_axis(lab.data.shape, zooms)
    rows, inst, p = knots.knot_table(lab.data, ct, zooms, axis)
    length_m = lab.data.shape[axis] * zooms[axis] / 1000
    doc = {"case": case, "zooms": zooms, "axis": int(axis), "length_m": round(length_m, 3),
           "pith_every_50": [[int(z)] + [round(float(v), 1) for v in p[z]] for z in range(0, len(p), 50)],
           "knots": rows,
           "summary": {"n": len(rows), "per_m": round(len(rows) / length_m, 2),
                       "by_diameter_per_m": {cls: round(sum(lo <= r["d_max_mm"] < hi for r in rows) / length_m, 2)
                                             for cls, lo, hi in (("<5 mm (not graded)", 0, 5), ("5-20 mm", 5, 20),
                                                                 ("20-40 mm", 20, 40), ("40-60 mm", 40, 60),
                                                                 (">=60 mm", 60, 1e9))},
                       "d_max_ge_20": sum(r["d_max_mm"] >= 20 for r in rows),
                       "d_max_ge_40": sum(r["d_max_mm"] >= 40 for r in rows),
                       "reach_surface": sum(r["reaches_surface"] for r in rows),
                       "rot_touching": sum(r["rot_share"] > 0.05 for r in rows)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(doc, **J))
    _picture(case, lab.data, ct, inst, p, rows, zooms, axis, out / f"{case}.png")
    return doc


def _picture(case, L, ct, inst, p, rows, zooms, axis, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    n = L.shape[axis]
    zs = []
    for r in sorted(rows, key=lambda r: -r["volume_cm3"])[:3]:
        zs.append(int(np.clip(round(r["z_insert_mm"] / zooms[axis]), 0, n - 1)))
    zs = (zs + [n // 4, n // 2, 3 * n // 4])[:3]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.2))
    cmap = plt.get_cmap("tab20")
    for a, z in zip(ax[:3], zs):
        idx = [slice(None)] * 3
        idx[axis] = z
        img = np.asarray(ct[tuple(idx)], np.float32)
        a.imshow(img, cmap="gray", vmin=-900, vmax=500)
        I = np.asarray(inst[tuple(idx)])
        over = np.zeros(I.shape + (4,))
        k = I > 0
        over[k] = cmap((I[k] % 20) / 20.0)
        over[k, 3] = 0.55
        a.imshow(over)
        a.plot(p[z, 1], p[z, 0], "c+", ms=14, mew=2)
        a.set_title(f"{case} slice {z}")
        a.axis("off")
    for r in rows:
        ax[3].scatter(r["azimuth_deg"], r["z_insert_mm"], s=max(r["d_max_mm"], 2) ** 1.5,
                      c="tab:red" if r["rot_share"] > 0.05 else "tab:orange", alpha=0.7)
    ax[3].set_xlim(0, 360)
    ax[3].invert_yaxis()
    ax[3].set_xlabel("azimuth (deg)")
    ax[3].set_ylabel("z at the pith (mm)")
    ax[3].set_title(f"{len(rows)} knots (size = diameter, red = touching rot)")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def compare(out: Path, pred_dir: Path, ref_dir: Path, cases) -> dict:
    res = {}
    for c in cases:
        ref = volumes.load(ref_dir / f"{c}.nii.gz", np.uint8)
        pred = volumes.load(pred_dir / f"{c}.nii.gz", np.uint8).data
        zooms = tuple(float(z) for z in ref.zooms)
        axis = volumes.infer_log_axis(ref.data.shape, zooms)
        ct = volumes.load(ct_path(c)).data
        p = pith_line(ct, ref.data, zooms, axis)
        ri, rn = knots.instances(ref.data, p, zooms, axis)
        rr = knots.measure(ref.data, ri, rn, p, zooms, axis)
        pi, pn = knots.instances(pred, p, zooms, axis)
        pr = knots.measure(pred, pi, pn, p, zooms, axis)
        res[c] = knots.match(ri, rr, pi, pr)
        print(c, {k: res[c][k] for k in ("ref", "pred", "matched")}, res[c]["errors"]["d_max_mm"], flush=True)
    tot = {k: sum(r[k] for r in res.values()) for k in ("ref", "pred", "matched")}
    out.write_text(json.dumps({"cases": res, "total": tot}, **J))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "log":
        for c in sys.argv[3:]:
            d = one_log(c, Path(sys.argv[2]))
            print(c, d["summary"], flush=True)
    elif sys.argv[1] == "compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:])
    else:
        raise SystemExit(__doc__)
