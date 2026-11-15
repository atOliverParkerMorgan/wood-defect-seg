"""Images for the pin review page, one case per call (31 logs, then 21 gold parts).

python scripts/review2/render.py <index>   (cwd: the data repo)
-> $REVIEW_OUT/img/<case>_ct.jpg     cross-sections, a sprite of tiles (6 per row)
   $REVIEW_OUT/img/<case>_radial.jpg the planes along the log through its axis, a sprite (RCOLS per row)
   $REVIEW_OUT/cases/<case>.js       label sprites (new, old) as PNG data URIs, geometry, class volumes
Labels: new = the rebuilt final labels (logs: data/annotation/cases/<log>/final; gold: $REVIEW_GOLD_NEW);
old = the release in $REVIEW_BEFORE (default the 2026-10-19 release). The case list is the old release's.
Geometry the page relies on (scripts/review2/page.html, tileToVoxel/radialToVoxel): a tile is flipud(v[x0:x1, y0:y1, z].T);
plane a along the log runs through the axis (cx, cy) at theta = 180 * a / N_PLANES degrees from the x axis: its row r is
s = R - r voxels from the axis along theta (x = cx + s cos theta, y = cy + s sin theta), its column c the slices
z0 + c * z_step (the CT their mean, the labels the first). annotation.pins reads drawings on it the same way.
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(os.environ.get("REVIEW_REPO", Path.home() / "wood-defect-seg"))
BEFORE = REPO / os.environ.get("REVIEW_BEFORE", "data/release/final_labels_2026-10-19")
OUT = Path(os.environ.get("REVIEW_OUT", Path.home() / "rv2" / "page"))
GOLD_NEW = REPO / os.environ.get("REVIEW_GOLD_NEW", "data/raw/labels_final_v3")
K_LOG, K_GOLD, COLS = 36, 12, 6
N_PLANES, RCOLS = 16, 4


def cases():
    logs = sorted(p.name[:-7] for p in (BEFORE / "logs").glob("*.nii.gz"))
    gold = sorted(p.name[:-7] for p in (BEFORE / "gold").glob("*.nii.gz"))
    return logs + gold


def load(p, dtype):
    import nibabel as nib

    img = nib.load(str(p))
    return np.asarray(img.dataobj, dtype), [float(z) for z in img.header.get_zooms()[:3]]


def png_uri(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8), "L").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def jpg(a: np.ndarray, lo: float, hi: float, path: Path, q: int = 82):
    g = np.clip((a.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(g, "L").save(path, "JPEG", quality=q, optimize=True)


def sprite(tiles, cols):
    h, w = tiles[0].shape
    rows = (len(tiles) + cols - 1) // cols
    out = np.zeros((rows * h, cols * w), tiles[0].dtype)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return out


NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]


def disagreement_blobs(agreement: np.ndarray, labels: np.ndarray, zooms, axis: int, n: int = 8) -> list:
    """Where to look (round 5): the *n* largest 3D blobs inside the log (labels not Background or Ignore) where the
    voters disagree (agreement below 100 %), after an opening with a 3x3 square in the cross-section so the one-voxel bands
    along every class boundary drop out, leaving out blobs a fifth or more Bark (the bark line is the user-approved
    layer, not the voters'); per blob its voxel nearest its centre (x, y, z), mm3 and the classes it holds now (those
    over a fifth of it, most first)."""
    from scipy import ndimage as ndi

    m = (np.asarray(agreement) < 100) & (labels != 0) & (labels != 7)
    st = [3, 3, 3]
    st[axis] = 1
    m = ndi.binary_opening(m, np.ones(st, bool))
    lab, k = ndi.label(m, np.ones((3, 3, 3), bool))
    if not k:
        return []
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    sizes[0] = 0
    vox = float(np.prod(zooms))
    out = []
    objs = ndi.find_objects(lab)
    for i in np.argsort(sizes)[::-1]:
        if not sizes[i] or len(out) == n:
            break
        o = objs[i - 1]
        pts = np.argwhere(lab[o] == i)
        c = pts.mean(axis=0)
        x, y, z = (pts[np.argmin(((pts - c) ** 2).sum(1))] + [s.start for s in o]).tolist()
        cls = np.bincount(labels[o][lab[o] == i], minlength=8)
        if cls[4] >= 0.2 * sizes[i]:
            continue                        # on the bark line, which is the user-approved layer, not the voters'
        names = [NAMES[j] for j in np.argsort(cls)[::-1] if cls[j] >= 0.2 * sizes[i]]
        out.append({"x": int(x), "y": int(y), "z": int(z), "mm3": round(float(sizes[i]) * vox, 1), "classes": names})
    return out


def log_steps(case: str) -> dict:
    """The bark line and knot step a log was built with, for the page's chips."""
    cd = REPO / "data/annotation/cases" / case
    out = {}
    st = cd / "bark" / "status.json"
    if st.exists():
        ch = json.loads(st.read_text()).get("choices", {})
        if ch:
            top = max(ch, key=ch.get)
            out["bark"] = f"{top} ({ch[top]}/{sum(ch.values())} sectors)"
    out["knot"] = "apply" if (cd / "knot" / "applied.json").exists() else "leave"
    rf = cd / "bark" / "refine.json"
    learn = json.loads(rf.read_text()).get("learn") if rf.exists() else None
    if learn and learn.get("used"):        # round 4: where the bark is, learned from the user's drawings
        out["bark_learned"] = (f"learned from your drawings: {learn['n_bark'] + learn['n_wood']:,} drawn columns, "
                               f"{100 * learn['acc']:.0f} % of held-out stretches right")
    return out


def main():
    case = cases()[int(sys.argv[1])]
    is_log = case.startswith("DUB")
    if is_log:
        meta = json.loads((REPO / "data/annotation/cases" / case / "meta.json").read_text())
        ct, zo = load(REPO / meta["ct"], np.int16)
        new, _ = load(REPO / "data/annotation/cases" / case / "final" / f"{case}.nii.gz", np.uint8)
        old, _ = load(BEFORE / "logs" / f"{case}.nii.gz", np.uint8)
    else:
        ct, zo = load(REPO / "data/raw/images" / f"{case}_0000.nii.gz", np.int16)
        new, _ = load(GOLD_NEW / f"{case}.nii.gz", np.uint8)
        old, _ = load(BEFORE / "gold" / f"{case}.nii.gz", np.uint8)
    assert ct.shape == new.shape == old.shape, (ct.shape, new.shape, old.shape)
    n = ct.shape[2]
    valid = np.flatnonzero(~(new == 7).all(axis=(0, 1)) & (new != 0).any(axis=(0, 1)))
    z0, z1 = int(valid.min()), int(valid.max()) + 1
    log2d = ((new != 0) & (new != 7))[:, :, z0:z1].any(axis=2)
    xs, ys = np.flatnonzero(log2d.any(axis=1)), np.flatnonzero(log2d.any(axis=0))
    m = 6
    bx = (max(int(xs.min()) - m, 0), min(int(xs.max()) + 1 + m, ct.shape[0]))
    by = (max(int(ys.min()) - m, 0), min(int(ys.max()) + 1 + m, ct.shape[1]))
    sx, sy = slice(*bx), slice(*by)
    mat = ct[sx, sy, z0:z1:max((z1 - z0) // 40, 1)]
    inlog = ((new != 0) & (new != 7))[sx, sy, z0:z1:max((z1 - z0) // 40, 1)]
    lo = float(np.percentile(ct[sx, sy, z0:z1:50], 1))
    hi = float(np.percentile(mat[inlog], 99.5)) if inlog.any() else 300.0
    K = K_LOG if is_log else K_GOLD
    zs = np.unique(np.linspace(z0 + 2, z1 - 3, K).round().astype(int))
    # cross-sections: rows = y (image up), cols = x
    tile = lambda v, z: np.flipud(v[sx, sy, z].T)
    ct_t = [tile(ct, z) for z in zs]
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    jpg(sprite(ct_t, COLS), lo, hi, OUT / "img" / f"{case}_ct.jpg")
    new_sp = png_uri(sprite([tile(new, z) for z in zs], COLS))
    old_sp = png_uri(sprite([tile(old, z) for z in zs], COLS))
    # along the log: N_PLANES planes through its axis (the crop's centre), rows s = R .. -R, columns z0 + c * step
    from scipy import ndimage as ndi

    cx, cy = (bx[0] + bx[1]) // 2, (by[0] + by[1]) // 2
    R = max(bx[1] - bx[0], by[1] - by[0]) // 2 + 2
    step = max(int(round(zo[0] / zo[2])), 1)
    ncol = (z1 - z0) // step
    th = np.pi * np.arange(N_PLANES) / N_PLANES
    s_ = np.arange(R, -R - 1, -1, dtype=np.float64)
    PX, PY = cx + np.cos(th)[:, None] * s_[None, :], cy + np.sin(th)[:, None] * s_[None, :]
    IX = np.clip(np.rint(PX).astype(int), 0, ct.shape[0] - 1)
    IY = np.clip(np.rint(PY).astype(int), 0, ct.shape[1] - 1)
    rad_ct = np.zeros((N_PLANES, len(s_), ncol), np.float32)
    rad_new = np.zeros((N_PLANES, len(s_), ncol), np.uint8)
    rad_old = np.zeros_like(rad_new)
    for c in range(ncol):
        zc = z0 + c * step
        for z in range(zc, zc + step):
            rad_ct[:, :, c] += ndi.map_coordinates(ct[:, :, z].astype(np.float32), [PX.ravel(), PY.ravel()], order=1,
                                                   mode="nearest").reshape(PX.shape)
        rad_new[:, :, c], rad_old[:, :, c] = new[IX, IY, zc], old[IX, IY, zc]
    rad_ct /= step
    jpg(sprite(list(rad_ct), RCOLS), lo, hi, OUT / "img" / f"{case}_radial.jpg", q=80)
    rad_new_uri, rad_old_uri = png_uri(sprite(list(rad_new), RCOLS)), png_uri(sprite(list(rad_old), RCOLS))
    vox = float(np.prod(zo)) / 1e3
    nb, na = np.bincount(old.ravel(), minlength=8), np.bincount(new.ravel(), minlength=8)
    th, tw = ct_t[0].shape
    doc = {"case": case, "kind": "log" if is_log else "gold", "zooms": zo, "n_slices": n, "valid": [z0, z1],
           "crop": {"x": list(bx), "y": list(by)}, "tile": [tw, th], "cols": COLS, "z": [int(z) for z in zs],
           "window": [round(lo), round(hi)],
           "radial": {"n": N_PLANES, "cols": RCOLS, "cx": int(cx), "cy": int(cy), "R": int(R), "z0": int(z0),
                      "z_step": step, "width": int(ncol), "rows": int(len(s_))},
           "labels": {"new": new_sp, "old": old_sp, "radial_new": rad_new_uri, "radial_old": rad_old_uri},
           "vol": {"before": {k: round(float(nb[k]) * vox, 3) for k in range(1, 8)},
                   "after": {k: round(float(na[k]) * vox, 3) for k in range(1, 8)}},
           "changed_cm3": round(float((new != old).sum()) * vox, 3)}
    if is_log:
        doc.update(log_steps(case))
        ag = REPO / "data/annotation/cases" / case / "agreement.nii.gz"
        if ag.exists():                     # round 5: where to look
            doc["look"] = disagreement_blobs(load(ag, np.uint8)[0], new, zo, 2)
    (OUT / "cases" / f"{case}.js").write_text(f"window.REVIEW_CASE({json.dumps(case)}, {json.dumps(doc)});\n")
    print(case, doc["changed_cm3"], "cm3 changed", flush=True)


if __name__ == "__main__":
    main()
