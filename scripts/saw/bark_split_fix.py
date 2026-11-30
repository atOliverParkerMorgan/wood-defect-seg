"""A proposed fix for Bark labelled along an internal split (DUB_18, 2026-11-29/30), next to the release. Run from the
data repo, in a job.

    python bark_split_fix.py OUT_DIR CASE [CASE ...]

Conventions of the release README: Bark is a layer covering the log; a section split by a wide crack is one log and the
split is Crack. Bark voxels deeper than T under the log's closed outline (each cross-section closed over
knots.OUTLINE_CLOSE_MM and filled, so the split's faces are inside) are not that layer. T = the bark layer's own depth
on this log (99.5th percentile of the Bark depth on cross-sections without deep bark) + MARGIN_MM, at least MIN_T_MM.
Those voxels become Crack where they touch the split's Crack label (the crack's one-voxel margin) or are air
(CT < AIR_HU) connected to it, and Wood otherwise: isolated air-dark voxels (oak's earlywood vessels) stay Wood. Cross-sections with label 7 are left alone.

Writes OUT_DIR/<case>_proposed.nii.gz (the full labels with the fix), <case>_changes.nii.gz (1 = Bark -> Wood,
5 = Bark -> Crack, 0 elsewhere), <case>.json (volumes, slices, CT of the changed voxels against the log's real bark
and wood, components) and <case>_views.npz (crops of every STEP-th affected cross-section and one plane along the log
through the split: CT, release labels, proposed labels).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

BARK, CRACK, WOOD, IGNORE = 4, 5, 1, 7
MIN_T_MM, MARGIN_MM, DEEP_PROBE_MM = 15.0, 3.0, 20.0
AIR_HU = -500.0
MIN_COMP_MM3 = 5.0
STEP = 4
CROP = 360


def closed_depth(L: np.ndarray, zooms, axis: int) -> np.ndarray:
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    it = max(1, int(round(knots.OUTLINE_CLOSE_MM / min(sp))))
    st = ndi.generate_binary_structure(2, 1)
    solid = np.zeros(L.shape, bool)
    for z in range(L.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        sl = L[tuple(idx)] > 0
        if sl.any():
            solid[tuple(idx)] = ndi.binary_fill_holes(ndi.binary_closing(np.pad(sl, it), st, iterations=it)[it:-it, it:-it])
    return ndi.distance_transform_edt(solid, sampling=zooms).astype(np.float32)


def _sel(axis, z):
    idx = [slice(None)] * 3
    idx[axis] = z
    return tuple(idx)


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L, zooms, aff = lab.data, lab.zooms, lab.affine
    ct = np.asarray(volumes.load(cp).data)
    axis = volumes.infer_log_axis(L.shape, zooms)
    vox = float(np.prod(zooms))
    d = closed_depth(L, zooms, axis)
    other = tuple(a for a in range(3) if a != axis)
    bark = L == BARK
    deep_probe = (bark & (d > DEEP_PROBE_MM)).any(axis=other)
    has7 = (L == IGNORE).any(axis=other)
    ok_z = ~deep_probe & ~has7
    sh = [1, 1, 1]
    sh[axis] = -1
    ok3 = ok_z.reshape(sh)
    bd = d[bark & ok3]
    t_layer = float(np.percentile(bd, 99.5)) if bd.size else MIN_T_MM
    T = max(MIN_T_MM, t_layer + MARGIN_MM)
    clean = (~has7).reshape(sh)
    cand = bark & (d > T) & clean
    # drop specks
    comp, n = ndi.label(cand, np.ones((3, 3, 3), bool))
    sizes = np.bincount(comp.ravel(), minlength=n + 1) * vox
    keep = sizes >= MIN_COMP_MM3
    keep[0] = False
    cand = keep[comp]
    air = ct < AIR_HU
    # Crack grows only from the split's own Crack label: its one-voxel margin, and air connected to it through the
    # candidate voxels. Isolated air-dark voxels (oak's earlywood vessels) stay wood: no crack specks (round 8).
    crack = L == CRACK
    margin = cand & ndi.binary_dilation(crack, ndi.generate_binary_structure(3, 1))
    grow = (cand & air) | margin | crack
    gl, gn = ndi.label(grow, ndi.generate_binary_structure(3, 1))
    touch = np.zeros(gn + 1, bool)
    touch[np.unique(gl[crack])] = True
    touch[0] = False
    to_crack = cand & touch[gl]
    del gl, grow
    to_wood = cand & ~to_crack
    P = L.copy()
    P[to_wood] = WOOD
    P[to_crack] = CRACK
    C = np.zeros(L.shape, np.uint8)
    C[to_wood] = 1
    C[to_crack] = 5
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(P, aff), str(out / f"{case}_proposed.nii.gz"))
    nib.save(nib.Nifti1Image(C, aff), str(out / f"{case}_changes.nii.gz"))
    # what the changed voxels are, against this log's real bark (the layer) and wood
    layer = bark & (d <= T) & clean
    wood = (L == WOOD) & (d > 30.0) & clean
    rng = np.random.default_rng(0)

    def med(m):
        v = ct[m]
        if v.size > 200000:
            v = rng.choice(v, 200000, replace=False)
        return None if v.size == 0 else [round(float(q), 1) for q in np.percentile(v, (10, 50, 90))]

    per_z = cand.sum(axis=other)
    zs = np.nonzero(per_z)[0]
    comps = []
    lab2, n2 = ndi.label(cand, np.ones((3, 3, 3), bool))
    for i, sl in enumerate(ndi.find_objects(lab2), 1):
        m = lab2[sl] == i
        comps.append({"cm3": round(float(m.sum()) * vox / 1000, 2), "slices": [int(sl[axis].start), int(sl[axis].stop - 1)],
                      "depth_max_mm": round(float(d[sl][m].max()), 1)})
    comps.sort(key=lambda c: -c["cm3"])
    doc = {"case": case, "labels": str(lp), "T_mm": round(T, 1), "bark_layer_depth_p995_mm": round(t_layer, 1),
           "to_wood_cm3": round(float(to_wood.sum()) * vox / 1000, 2),
           "to_crack_cm3": round(float(to_crack.sum()) * vox / 1000, 2),
           "slices": [int(zs.min()), int(zs.max())] if zs.size else None, "slices_n": int(zs.size),
           "ct_p10_50_90": {"changed": med(cand), "bark_layer": med(layer), "wood": med(wood),
                            "crack": med((L == CRACK) & clean)},
           "components": comps[:20], "n_components": len(comps),
           "background_inside_cm3": round(float(((L == 0) & (d > T) & clean).sum()) * vox / 1000, 2)}
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "components"}), flush=True)
    if not zs.size:
        return doc
    # views: crops round the changed region, every STEP-th affected slice (plus margins) and a plane along the log
    yy, xx = [np.nonzero(cand.any(axis=tuple(a for a in range(3) if a != k)))[0] for k in other]
    cy, cx = int((yy.min() + yy.max()) // 2), int((xx.min() + xx.max()) // 2)
    h = CROP // 2
    y0 = int(np.clip(cy - h, 0, L.shape[other[0]] - CROP))
    x0 = int(np.clip(cx - h, 0, L.shape[other[1]] - CROP))
    z_lo, z_hi = max(int(zs.min()) - 8, 0), min(int(zs.max()) + 8, L.shape[axis] - 1)
    zlist = list(range(z_lo, z_hi + 1, STEP))
    wl = (-900.0, 300.0)

    def g(a):
        return np.clip((np.asarray(a, np.float32) - wl[0]) / (wl[1] - wl[0]) * 255, 0, 255).astype(np.uint8)
    cts, ls, ps, nchg = [], [], [], []
    for z in zlist:
        s = _sel(axis, z)
        crop = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        cts.append(g(np.asarray(slice_of(ct, axis, z))[crop]))
        ls.append(np.asarray(slice_of(L, axis, z))[crop])
        ps.append(np.asarray(slice_of(P, axis, z))[crop])
        nchg.append(int(C[s].astype(bool).sum()))
    # the plane along the log: through the changed voxels' centre, along their main in-plane direction
    pts = np.argwhere(cand)
    pts = pts[rng.choice(len(pts), min(len(pts), 50000), replace=False)]
    q = pts[:, list(other)].astype(float) * np.array([zooms[k] for k in other])
    q -= q.mean(0)
    ev, vec = np.linalg.eigh(np.cov(q.T))
    u = vec[:, -1] / np.array([zooms[k] for k in other])        # direction in voxels
    u /= np.linalg.norm(u)
    c0 = pts[:, list(other)].mean(0)
    tt = np.arange(-CROP // 2, CROP // 2)
    py, px = c0[0] + tt * u[0], c0[1] + tt * u[1]
    zz = np.arange(z_lo, z_hi + 1)
    coords = [None, None, None]
    coords[axis] = np.repeat(zz[:, None], len(tt), 1).astype(float)
    coords[other[0]] = np.repeat(py[None, :], len(zz), 0)
    coords[other[1]] = np.repeat(px[None, :], len(zz), 0)
    long_ct = g(ndi.map_coordinates(ct.astype(np.float32), coords, order=1))
    long_l = ndi.map_coordinates(L, coords, order=0)
    long_p = ndi.map_coordinates(P, coords, order=0)
    np.savez_compressed(out / f"{case}_views.npz", z=np.array(zlist), ct=np.stack(cts), lab=np.stack(ls),
                        prop=np.stack(ps), n_changed=np.array(nchg), crop=np.array([y0, x0, CROP]),
                        long_ct=long_ct, long_lab=long_l, long_prop=long_p, long_z=zz, sp=np.array([zooms[k] for k in other]),
                        za=float(zooms[axis]))
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
