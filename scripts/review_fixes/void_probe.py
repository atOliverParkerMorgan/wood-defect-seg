"""Read-only probe of the final labels: background voids inside the log, per-slice class areas.

python void_probe.py <index>    (index into cases(): 31 logs, then 21 gold parts)
-> ~/review_probe/out/<case>.voids.json, <case>.profile.npz, <case>_void<k>.png
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path.home() / "wood-defect-seg"
OUT = Path.home() / "review_probe" / "out"
MIN_MM3 = 50.0
MIN_DEPTH_MM = 3.0
PAL = np.array([[0, 0, 0, 0], [.2, .8, .2, 0], [.95, .6, .1, .5], [.6, .2, .85, .7], [.6, .4, .2, .35],
                [1, 0, 0, .7], [0, .5, 1, .85], [.5, .5, .5, .3]])


def cases():
    root = REPO / "data/annotation/cases"
    logs = sorted(d.name for d in root.iterdir() if (d / "final").is_dir() and (d / "meta.json").exists())
    gold = sorted(p.name[:-7] for p in (REPO / "data/raw/labels_final").glob("*.nii.gz"))
    return logs + gold


def paths(case):
    if case.startswith("DUB"):
        meta = json.loads((REPO / "data/annotation/cases" / case / "meta.json").read_text())
        return REPO / meta["ct"], REPO / "data/annotation/cases" / case / "final" / f"{case}.nii.gz"
    return REPO / "data/raw/images" / f"{case}_0000.nii.gz", REPO / "data/raw/labels_final" / f"{case}.nii.gz"


def main():
    case = cases()[int(sys.argv[1])]
    OUT.mkdir(parents=True, exist_ok=True)
    ctp, lp = paths(case)
    img = nib.load(str(lp))
    zo = [float(z) for z in img.header.get_zooms()[:3]]
    lab = np.asarray(img.dataobj, np.uint8)
    ct = np.asarray(nib.load(str(ctp)).dataobj, np.int16)
    n = lab.shape[2]
    counts = np.zeros((n, 8), np.int64)
    cand = np.zeros(lab.shape, bool)
    for z in range(n):
        s = lab[:, :, z]
        counts[z] = np.bincount(s.ravel(), minlength=8)[:8]
        if (s == 7).all():
            continue
        inside = ndi.binary_fill_holes((s != 0) & (s != 7))
        if not inside.any():
            continue
        depth = ndi.distance_transform_edt(inside & (s != 4)) * zo[0]
        cand[:, :, z] = inside & (s == 0) & (depth >= MIN_DEPTH_MM)
    np.savez_compressed(OUT / f"{case}.profile.npz", counts=counts, zooms=np.array(zo))
    cc, k = ndi.label(cand, np.ones((3, 3, 3), bool))
    vox = float(np.prod(zo))
    sizes = np.bincount(cc.ravel(), minlength=k + 1)
    sizes[0] = 0
    objs = ndi.find_objects(cc)
    order = [i for i in np.argsort(sizes)[::-1] if sizes[i] * vox >= MIN_MM3]
    res = []
    for rank, i in enumerate(order):
        s = objs[i - 1]
        pad = tuple(slice(max(q.start - 3, 0), q.stop + 3) for q in s)
        m = cc[pad] == i
        ring = ndi.binary_dilation(m, iterations=2) & ~m
        nb = np.bincount(lab[pad][ring], minlength=8)[:8]
        thick = max(float(ndi.distance_transform_edt(m[:, :, z]).max()) for z in range(m.shape[2]) if m[:, :, z].any())
        pts = np.argwhere(m) + [q.start for q in pad]
        c = pts.mean(0).round().astype(int)
        rec = {"rank": rank, "mm3": round(float(sizes[i] * vox), 1), "centre": c.tolist(),
               "extent_mm": [round((q.stop - q.start) * zo[j], 1) for j, q in enumerate(s)],
               "max_halfwidth_mm": round(thick * zo[0], 2),
               "ct_median": float(np.median(ct[pad][m])),
               "ct_ring_median": float(np.median(ct[pad][ring])),
               "neighbours_pct": {str(j): round(100 * float(nb[j]) / float(nb.sum()), 1) for j in range(8) if nb[j]}}
        res.append(rec)
        if rank < 6:
            render(case, ct, lab, c, zo, rank, s)
    doc = {"case": case, "zooms": zo, "n_voids": len(res), "total_mm3": round(sum(r["mm3"] for r in res), 1), "voids": res}
    (OUT / f"{case}.voids.json").write_text(json.dumps(doc, indent=1))
    print(case, doc["n_voids"], doc["total_mm3"], flush=True)


def _interior_bg(lv):
    inside = ndi.binary_fill_holes((lv != 0) & (lv != 7))
    return inside & (lv == 0)


def render(case, ct, lab, c, zo, rank, s):
    X, Y, Z = (int(v) for v in c)
    H = int(max(50, 0.8 * max(s[0].stop - s[0].start, s[1].stop - s[1].start)))
    HZ = int(max(160, 0.7 * (s[2].stop - s[2].start)))
    xs, ys, zs = slice(max(X - H, 0), X + H), slice(max(Y - H, 0), Y + H), slice(max(Z - HZ, 0), Z + HZ)
    cross = (f"cross-section z={Z}", ct[xs, ys, Z].T, lab[xs, ys, Z].T, _interior_bg(lab[xs, ys, Z]).T, 1.0)
    lx, ly = lab[X, ys, zs], lab[xs, Y, zs]
    # along the log: rows = in-plane axis, columns = z; a pixel is zo[1] tall and zo[2] wide
    alx = (f"along the log, x={X}", ct[X, ys, zs], lx, _interior_bg_long(lab, X, ys, zs, 0), zo[1] / zo[2])
    aly = (f"along the log, y={Y}", ct[xs, Y, zs], ly, _interior_bg_long(lab, Y, xs, zs, 1), zo[0] / zo[2])
    fig = plt.figure(figsize=(16, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.6, 1.6])
    for j, (t, cv, lv, ib, asp) in enumerate((cross, alx, aly)):
        for r in range(2):
            a = fig.add_subplot(gs[r, j])
            a.imshow(cv, cmap="gray", vmin=-1024, vmax=300, origin="lower", interpolation="nearest", aspect=asp)
            a.axis("off")
            if r == 1:
                o = PAL[lv].copy()
                o[ib] = [1, 0, 1, .8]
                a.imshow(o, origin="lower", interpolation="nearest", aspect=asp)
            else:
                a.set_title(f"{case} void {rank}: {t}", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / f"{case}_void{rank}.png", dpi=55)
    plt.close(fig)


def _interior_bg_long(lab, fixed, inpl, zs, ax):
    """Interior background on a plane along the log, from per-slice fills (a cross-section defines 'inside')."""
    cols = []
    for z in range(*zs.indices(lab.shape[2])):
        sl = lab[:, :, z]
        ib = np.zeros(sl.shape, bool) if (sl == 7).all() else _interior_bg(sl)
        cols.append(ib[fixed, inpl] if ax == 0 else ib[inpl, fixed])
    return np.stack(cols, axis=1)


if __name__ == "__main__":
    main()
