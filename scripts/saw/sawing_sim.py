"""The sawing simulation per log (wood_seg.analysis.sawing; docs/specs/SAWMILL_LAYERS.md). Run from the data repo, in a
job.

    python sawing_sim.py OUT_DIR CASE...

Classes from: the release labels (rot, crack, insect), the anatomy layer (under bark, the pith tube), the knot table v2
(KNOT_DIR: instance volume and kinds; trace/speck -> pin knot, edge -> wood) and its states (STATE_DIR/<case>_state.csv:
dead knots, and partly dead knots beyond dead_from_r_mm). Reduced to cells of FACTOR x FACTOR in plane and ZFACTOR
along the log, a cell taking its worst class. Writes OUT_DIR/<case>.json (value per rotation and offset, the best
and worst, the boards of the best) and OUT_DIR/<case>.png (value against rotation; the best and the worst rotation's
board faces).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.analysis import knots as K  # noqa: E402
from wood_seg.analysis import sawing as S  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

FACTOR, ZFACTOR = 2, 2
THETAS = list(range(0, 180, 10))
REL = os.environ.get("REL", "2026-11-26")
ANAT = Path(os.environ.get("ANATOMY_DIR", f"data/derived/anatomy/{REL}"))
KDIR = Path(os.environ.get("KNOT_DIR", f"data/derived/knots/{REL}"))
SDIR = Path(os.environ.get("STATE_DIR", f"data/derived/knot_state/{REL}"))
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
SEVERITY = [S.OUT, S.WOOD, S.PIN, S.KNOT_SOUND, S.CRACK, S.INSECT, S.KNOT_DEAD, S.ROT, S.PITH]


def class_slice(Lz, Az, Iz, kind_of, dead_from, r_mm):
    """Fine classes of one slice."""
    c = np.zeros(Lz.shape, np.uint8)
    under = np.isin(Az, (1, 2, 5))
    c[under] = S.WOOD
    c[under & (Lz == 3)] = S.ROT
    c[under & (Lz == 5)] = S.CRACK
    c[under & (Lz == 6)] = S.INSECT
    knot = under & (Lz == 2) & (Iz > 0)
    if knot.any():
        ids = Iz[knot]
        k = kind_of[ids]                                   # 0 wood (edge), 1 pin, 2 sound, 3 dead, 4 partly
        df = dead_from[ids]
        rr = r_mm[knot]
        cls = np.select([k == 1, k == 2, k == 3, (k == 4) & (rr >= df), k == 4],
                        [S.PIN, S.KNOT_SOUND, S.KNOT_DEAD, S.KNOT_DEAD, S.KNOT_SOUND], S.WOOD)
        c[knot] = cls
    c[under & (Az == 5)] = S.PITH
    return c


def reduce_cells(fine: np.ndarray) -> np.ndarray:
    """(z, y, x) fine classes -> coarse cells: outside unless half the cell is under bark; else its worst class."""
    nz, ny, nx = fine.shape
    fz, f = ZFACTOR, FACTOR
    fine = fine[: nz // fz * fz, : ny // f * f, : nx // f * f]
    b = fine.reshape(nz // fz, fz, ny // f, f, nx // f, f).transpose(0, 2, 4, 1, 3, 5).reshape(nz // fz, ny // f,
                                                                                              nx // f, -1)
    rank = np.zeros(9, np.uint8)
    for i, c in enumerate(SEVERITY):
        rank[c] = i
    worst = np.asarray(SEVERITY, np.uint8)[rank[b].max(axis=-1)]
    inside = (b != S.OUT).mean(axis=-1) >= 0.5
    return np.where(inside, np.where(worst == S.OUT, S.WOOD, worst), S.OUT).astype(np.uint8)


def one(case: str, out: Path) -> dict:
    lp, _ = paths(case)
    lab = volumes.load(lp, np.uint8)
    L, zooms = lab.data, lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    A = volumes.load(ANAT / f"{case}.nii.gz", np.uint8).data
    inst = volumes.load(KDIR / f"{case}.nii.gz").data
    pith = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
    rows = list(csv.DictReader(open(KDIR / f"{case}.csv")))
    states = {int(r["knot"]): r for r in csv.DictReader(open(SDIR / f"{case}_state.csv"))} \
        if (SDIR / f"{case}_state.csv").exists() else {}
    n_id = int(max([int(r["knot"]) for r in rows], default=0)) + 1
    kind_of = np.zeros(n_id, np.uint8)
    dead_from = np.full(n_id, np.inf, np.float32)
    for r in rows:
        k = int(r["knot"])
        if r["kind"] in ("trace", "speck"):
            kind_of[k] = 1
        elif r["kind"] == "knot":
            st = states.get(k, {}).get("state", "sound")
            kind_of[k] = {"sound": 2, "unsure": 2, "dead": 3, "partly": 4}.get(st, 2)
            if st == "partly" and states[k].get("dead_from_r_mm") not in (None, ""):
                dead_from[k] = float(states[k]["dead_from_r_mm"])
    n = L.shape[axis]
    other = [k for k in range(3) if k != axis]
    shape2 = [L.shape[k] for k in other]
    yy, xx = np.mgrid[:shape2[0], :shape2[1]]
    fine = np.zeros((n, *shape2), np.uint8)
    for z in range(n):
        Lz = np.asarray(slice_of(L, axis, z))
        if (Lz == 7).any():
            continue
        Iz = np.asarray(slice_of(inst, axis, z))
        r_mm = np.hypot((yy - pith[z, 0]) * sp[0], (xx - pith[z, 1]) * sp[1]) if np.isfinite(pith[z, 0]) else \
            np.zeros(shape2)
        fine[z] = class_slice(Lz, np.asarray(slice_of(A, axis, z)), np.clip(Iz, 0, n_id - 1), kind_of, dead_from, r_mm)
    C = reduce_cells(fine)
    del fine
    valid = np.nonzero((C != S.OUT).sum(axis=(1, 2)) > 100)[0]
    C = C[valid[0]: valid[-1] + 1]
    # the straight axis: a line fitted through the slices' centroids (a log is sawn straight)
    cz = np.arange(len(C))
    cen = np.array([np.argwhere(C[z] != S.OUT).mean(axis=0) for z in cz])
    fit = np.stack([np.polyval(np.polyfit(cz, cen[:, d], 1), cz) for d in range(2)], 1)
    cell = (float(zooms[axis]) * ZFACTOR, sp[0] * FACTOR)
    res = S.simulate(C, fit, cell, THETAS)
    vals = np.array([r["value"] for r in res])
    best, worst = res[int(np.argmax(vals))], res[int(np.argmin(vals))]
    med = float(np.median(vals))
    doc = {"case": case, "release": str(_release()), "cell_mm": cell, "length_mm": round(len(C) * cell[0], 1),
           "thick_mm": S.THICK_MM, "kerf_mm": S.KERF_MM, "prices": S.PRICE,
           "best": {k: best[k] for k in ("theta", "offset_mm", "value", "volume_cm3", "grades")},
           "worst": {k: worst[k] for k in ("theta", "offset_mm", "value", "volume_cm3", "grades")},
           "median_value": round(med, 1), "gain_best_vs_median": round(best["value"] / med - 1, 3) if med else None,
           "gain_best_vs_worst": round(best["value"] / max(worst["value"], 1e-6) - 1, 3),
           "per_rotation": [{k: r[k] for k in ("theta", "offset_mm", "value", "grades")} for r in res],
           "best_boards": best["boards"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    _sheet(case, C, fit, cell, res, best, worst, out / f"{case}.png")
    print(case, doc["best"], "median", med, "gain", doc["gain_best_vs_median"], flush=True)
    return doc


def _sheet(case, C, fit, cell, res, best, worst, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    cmap = np.array([[222, 200, 160], [222, 200, 160], [240, 150, 40], [120, 60, 20], [200, 40, 200], [230, 30, 30],
                     [40, 200, 90], [60, 60, 255], [250, 220, 60]], np.uint8)
    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.7, 1, 1])
    a = fig.add_subplot(gs[0])
    for off in sorted({r["offset_mm"] for r in res}):
        sel = [r for r in res if r["offset_mm"] == off]
        a.plot([r["theta"] for r in sel], [r["value"] for r in sel], "o-", label=f"offset {off:.1f} mm")
    a.set_xlabel("rotation (deg)")
    a.set_ylabel("value (cm3 x price)")
    a.legend()
    a.set_title(f"{case}: board value against rotation (27 mm boards, grades A-D)")
    for row, r in ((1, best), (2, worst)):
        R = S.rotate_slices(C, fit, r["theta"])
        bs = S.boards(R, cell, r["offset_mm"])
        sub = gs[row].subgridspec(1, max(1, len(bs)))
        for j, (b, info) in enumerate(zip(bs, r["boards"])):
            ax = fig.add_subplot(sub[j])
            ax.imshow(cmap[b["face"]].transpose(1, 0, 2), aspect="auto", interpolation="nearest")
            ax.set_title(f"{info['grade']} {info['clear_share']:.2f}", fontsize=9)
            ax.axis("off")
        fig.text(0.01, 0.62 - 0.31 * (row - 1), f"{'best' if row == 1 else 'worst'}: {r['theta']:.0f} deg, "
                 f"value {r['value']:.0f}, {r['grades']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
