"""9a: is the heartwood/sapwood step visible in this CT? (docs/specs/VALUE_7_12.md). Run from the data repo, in a job.

    python sapwood_feasibility.py OUT_DIR CASE...

Per case: N_SLABS slabs (SLAB slices averaged) evenly over the scan without label 7; each is unwrapped below the inner
edge of the bark layer (wood_seg.analysis.sapwood). Writes OUT_DIR/<case>.json (the measures per slab),
OUT_DIR/<case>.npz (strips, profiles) and OUT_DIR/<case>_<k>.png (cross-section, raw strip, local-contrast strip,
sector profiles with their steps) for three of the slabs.
Labels: RELEASE (env; default from configs/versions.json) for logs, GOLD (env, default data/raw/labels_final_v10) for parts.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from wood_seg.analysis import sapwood as sw
from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of

HERE = Path(__file__).resolve().parents[2]
N_SLABS = 6
SLAB = 11                 # slices averaged (4.4 mm at 0.4 mm)
PNG_SLABS = (1, 3, 4)


def _release() -> Path:
    if os.environ.get("RELEASE"):
        return Path(os.environ["RELEASE"])
    v = json.loads((HERE / "configs" / "versions.json").read_text())
    return Path(f"data/release/final_labels_{v['current']['release']}")


def paths(case: str):
    if "_part" in case:
        return (Path(os.environ.get("GOLD", "data/raw/labels_final_v10")) / f"{case}.nii.gz",
                Path("data/raw/images") / f"{case}_0000.nii.gz")
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
    return _release() / "logs" / f"{case}.nii.gz", Path(meta["ct"])


def slabs(L: np.ndarray, axis: int):
    n = L.shape[axis]
    ok = []
    for z in range(SLAB, n - SLAB, 5):
        s = slice_of(L, axis, z)
        if (s == 7).any():
            continue
        ok.append((z, int(np.isin(s, sw.INSIDE).sum())))
    if not ok:
        return []
    zs = np.array([z for z, _ in ok])
    area = np.array([a for _, a in ok])
    zs = zs[area >= 0.7 * np.median(area)]
    pick = np.linspace(0, len(zs) - 1, N_SLABS + 2)[1:-1].round().astype(int)
    return [int(zs[i]) for i in pick]


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    ct = volumes.load(cp).data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(lab.data.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    doc = {"case": case, "labels": str(lp), "axis": int(axis), "slab_slices": SLAB, "slabs": []}
    arrs = {}
    for k, z in enumerate(slabs(lab.data, axis)):
        h = SLAB // 2
        g = np.mean([np.asarray(slice_of(ct, axis, zz), np.float32) for zz in range(z - h, z + h + 1)], axis=0)
        L = np.asarray(slice_of(lab.data, axis, z))
        s = sw.unwrap(g, L, sp)
        f = sw.feasibility(s)
        f["z"] = z
        doc["slabs"].append(f)
        prof = sw.sector_profiles(s)
        arrs.update({f"grey_{k}": s.grey.astype(np.float16), f"wood_{k}": s.wood, f"prof_{k}": prof,
                     f"edge_{k}": s.r_edge, f"centre_{k}": s.centre, f"z_{k}": z})
        if k in PNG_SLABS:
            _picture(case, k, z, g, L, s, prof, f, sp, out / f"{case}_{k}.png")
        print(case, z, f["ring_variation"], f["median_z"], f["depth_median_mm"], f["depth_iqr_mm"], flush=True)
    arrs["depth"] = s.depth
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{case}.npz", **arrs)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    return doc


def _picture(case, k, z, g, L, s, prof, f, sp, path):
    from wood_seg.annotation.common import pyplot

    plt = pyplot()
    wood_vals = s.grey[s.wood & (s.depth[:, None] > 0)]
    lo, hi = np.percentile(wood_vals, [1, 99]) if wood_vals.size else (-900, 300)
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 2.2, 1.2])
    a0 = fig.add_subplot(gs[:, 0])
    a0.imshow(g, cmap="gray", vmin=-900, vmax=hi)
    th = s.theta
    for d, col in ((0, "c"), (sw.SEARCH_MM[0], "y"), (sw.SEARCH_MM[1], "y")):
        R = s.r_edge - d
        a0.plot((s.centre[1] + R * np.cos(th)) / sp[1], (s.centre[0] + R * np.sin(th)) / sp[0], col, lw=0.7)
    for i in range(sw.N_SECT):                                   # sector borders
        t = 2 * np.pi * i / sw.N_SECT
        R = np.interp(t, th, s.r_edge, period=2 * np.pi)
        a0.plot([s.centre[1] / sp[1], (s.centre[1] + R * np.cos(t)) / sp[1]],
                [s.centre[0] / sp[0], (s.centre[0] + R * np.sin(t)) / sp[0]], "m:", lw=0.6)
        a0.text((s.centre[1] + 0.8 * R * np.cos(t + np.pi / sw.N_SECT)) / sp[1],
                (s.centre[0] + 0.8 * R * np.sin(t + np.pi / sw.N_SECT)) / sp[0], str(i), color="m")
    a0.set_title(f"{case} z={z} (mean of {SLAB} slices); cyan = inner bark edge, yellow = 5/60 mm under it")
    a0.axis("off")
    ext = [0, 360, s.depth[-1], s.depth[0]]
    a1 = fig.add_subplot(gs[0, 1])
    a1.imshow(s.grey, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=ext)
    a1.set_title("unwrapped below the inner bark edge (depth mm down, angle across)")
    a1.set_ylabel("depth below the bark's inner edge (mm)")
    for i, x in enumerate(f["sectors"]):
        if x["depth_mm"] is not None:
            a1.plot([i * 45 + 2, i * 45 + 43], [x["depth_mm"]] * 2, "r-", lw=1.2)
    a2 = fig.add_subplot(gs[1, 1])
    lc = sw.local_contrast(s.grey, None, rows_mm=8.0, cols_deg=10.0)
    import scipy.ndimage as ndi
    a2.imshow(ndi.uniform_filter1d(lc, 9, axis=1, mode="wrap"), cmap="gray", vmin=-2, vmax=2, aspect="auto",
              extent=ext)
    a2.set_title("local contrast (8 mm x 10 deg), smoothed 4.5 deg along the rings")
    a2.set_xlabel("angle (deg)")
    a3 = fig.add_subplot(gs[0, 2])
    a4 = fig.add_subplot(gs[1, 2], sharex=a3)
    cm = plt.get_cmap("tab10")
    for i, p in enumerate(prof):
        a3.plot(s.depth, p, color=cm(i), lw=1, label=f"sector {i}")
        a4.plot(s.depth, sw.step(p), color=cm(i), lw=1)
    for a in (a3, a4):
        a.axvspan(*sw.SEARCH_MM, color="y", alpha=0.08)
        a.axvline(0, color="c", lw=0.7)
    a3.set_title(f"median healthy-wood grey per sector; ring variation {f['ring_variation']}")
    a3.legend(fontsize=7, ncol=2)
    a4.axhline(0, color="k", lw=0.5)
    for sgn in (-1, 1):
        a4.axhline(sgn * 3 * f["ring_variation"], color="r", lw=0.6, ls="--")
    a4.set_title(f"step (3 mm above - 3 mm below); dashed = 3x ring variation; median z {f['median_z']}")
    a4.set_xlabel("depth below the bark's inner edge (mm)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=65)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
