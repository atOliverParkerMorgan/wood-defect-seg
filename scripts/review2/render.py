"""Images for the pin review page, one case per call (31 logs, then 21 gold parts).

python scripts/review2/render.py <index>   (cwd: the data repo)
-> $REVIEW_OUT/img/<case>_ct.jpg     cross-sections, a sprite of tiles (6 per row)
   $REVIEW_OUT/img/<case>_long.jpg   two planes along the log (x then y), stacked
   $REVIEW_OUT/cases/<case>.js       label sprites (new, old) as PNG data URIs, geometry, class volumes
Labels: new = the rebuilt final labels (logs: data/annotation/cases/<log>/final; gold: $REVIEW_GOLD_NEW);
old = the release in $REVIEW_BEFORE (default the 2026-10-19 release). The case list is the old release's.
Geometry the page relies on (scripts/review2/page.html, tileToVoxel/longToVoxel): a tile is flipud(v[x0:x1, y0:y1, z].T);
plane 0 along the log is v[cx, y0:y1, :] and plane 1 v[x0:x1, cy, :], rows flipped, one column per z_step slices.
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
    # along the log through the log's centre: plane x = cx (rows y, cols z) and y = cy (rows x, cols z)
    cx, cy = (bx[0] + bx[1]) // 2, (by[0] + by[1]) // 2
    step = max(int(round(zo[0] / zo[2])), 1)

    def plane(v, which, reduce):
        p = v[cx, sy, :] if which == "x" else v[sx, cy, :]
        p = np.flipud(p)                                  # in-plane axis up
        if reduce == "mean":
            k = (p.shape[1] // step) * step
            return p[:, :k].reshape(p.shape[0], -1, step).mean(axis=2)
        return p[:, ::step][:, : p.shape[1] // step]

    long_ct = [plane(ct, w, "mean") for w in ("x", "y")]
    wmax = max(a.shape[1] for a in long_ct)
    pad = lambda a, fill: np.pad(a, ((0, 0), (0, wmax - a.shape[1])), constant_values=fill)
    jpg(np.vstack([pad(a, lo) for a in long_ct]), lo, hi, OUT / "img" / f"{case}_long.jpg", q=85)
    long_new = png_uri(np.vstack([pad(plane(new, w, "pick"), 0) for w in ("x", "y")]))
    long_old = png_uri(np.vstack([pad(plane(old, w, "pick"), 0) for w in ("x", "y")]))
    vox = float(np.prod(zo)) / 1e3
    nb, na = np.bincount(old.ravel(), minlength=8), np.bincount(new.ravel(), minlength=8)
    th, tw = ct_t[0].shape
    doc = {"case": case, "kind": "log" if is_log else "gold", "zooms": zo, "n_slices": n, "valid": [z0, z1],
           "crop": {"x": list(bx), "y": list(by)}, "tile": [tw, th], "cols": COLS, "z": [int(z) for z in zs],
           "window": [round(lo), round(hi)], "long": {"rows": [long_ct[0].shape[0], long_ct[1].shape[0]],
                                                      "width": int(wmax), "z_step": step, "cx": int(cx), "cy": int(cy)},
           "labels": {"new": new_sp, "old": old_sp, "long_new": long_new, "long_old": long_old},
           "vol": {"before": {k: round(float(nb[k]) * vox, 3) for k in range(1, 8)},
                   "after": {k: round(float(na[k]) * vox, 3) for k in range(1, 8)}},
           "changed_cm3": round(float((new != old).sum()) * vox, 3)}
    if is_log:
        doc.update(log_steps(case))
    (OUT / "cases" / f"{case}.js").write_text(f"window.REVIEW_CASE({json.dumps(case)}, {json.dumps(doc)});\n")
    print(case, doc["changed_cm3"], "cm3 changed", flush=True)


if __name__ == "__main__":
    main()
