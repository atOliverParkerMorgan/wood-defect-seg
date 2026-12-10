"""Images for the final-label review page, one case per call (31 logs, then 21 gold parts).

python review_render.py <index>   (cwd: the data repo)
-> ~/review_fix/page/img/<case>_ct.jpg       cross-sections, a sprite of tiles (6 per row)
   ~/review_fix/page/img/<case>_long.jpg     two planes along the log (x then y), stacked
   ~/review_fix/page/img/<case>_chg.jpg      before/after views of the biggest changes, stacked
   ~/review_fix/page/cases/<case>.js         label sprites (new, old) as PNG data URIs + geometry + change list
Labels: new = the rebuilt final labels (logs) or labels_final_v2 (gold); old = the 2026-10-13 release.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os

REPO = Path(os.environ.get("REVIEW_REPO", Path.home() / "wood-defect-seg"))
REL = REPO / "data/release/final_labels_2026-10-13"
OUT = Path(os.environ.get("REVIEW_OUT", Path.home() / "review_fix" / "page"))
GOLD_NEW = Path(os.environ.get("REVIEW_GOLD_NEW", REPO / "data/raw/labels_final_v2"))
K_LOG, K_GOLD, COLS = 36, 12, 6
PAL = np.array([[0, 0, 0, 0], [.2, .8, .2, .12], [.95, .6, .1, .5], [.6, .2, .85, .75], [.6, .4, .2, .4],
                [1, 0, 0, .75], [0, .5, 1, .9], [.5, .5, .5, .35]])
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]


def cases():
    logs = sorted(p.name[:-7] for p in (REL / "logs").glob("*.nii.gz"))
    gold = sorted(p.name[:-7] for p in (REL / "gold").glob("*.nii.gz"))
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


def main():
    case = cases()[int(sys.argv[1])]
    is_log = case.startswith("DUB")
    if is_log:
        meta = json.loads((REPO / "data/annotation/cases" / case / "meta.json").read_text())
        ct, zo = load(REPO / meta["ct"], np.int16)
        new, _ = load(REPO / "data/annotation/cases" / case / "final" / f"{case}.nii.gz", np.uint8)
        old, _ = load(REL / "logs" / f"{case}.nii.gz", np.uint8)
    else:
        ct, zo = load(REPO / "data/raw/images" / f"{case}_0000.nii.gz", np.int16)
        new, _ = load(GOLD_NEW / f"{case}.nii.gz", np.uint8)
        old, _ = load(REL / "gold" / f"{case}.nii.gz", np.uint8)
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
    # cross-sections: rows = y (image up), cols = x; flip so y grows upward like the other pages
    tile = lambda v, z: np.flipud(v[sx, sy, z].T)
    ct_t = [tile(ct, z) for z in zs]
    OUT.joinpath("img").mkdir(parents=True, exist_ok=True)
    OUT.joinpath("cases").mkdir(parents=True, exist_ok=True)
    jpg(sprite(ct_t, COLS), lo, hi, OUT / "img" / f"{case}_ct.jpg")
    new_sp = png_uri(sprite([tile(new, z) for z in zs], COLS))
    old_sp = png_uri(sprite([tile(old, z) for z in zs], COLS))
    # along the log through the log's centre: plane x = cx (rows y, cols z) and y = cy (rows x, cols z)
    cx, cy = (bx[0] + bx[1]) // 2, (by[0] + by[1]) // 2
    step = max(int(round(zo[0] / zo[2])), 1)
    zl = slice(0, n)

    def plane(v, which, reduce):
        p = v[cx, sy, zl] if which == "x" else v[sx, cy, zl]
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
    # changes: 26-connected components of new != old, biggest first
    ch = new != old
    vox = float(np.prod(zo)) / 1e3
    changes = []
    if ch.any():
        cl, k = ndi.label(ch, np.ones((3, 3, 3), bool))
        sizes = np.bincount(cl.ravel())
        sizes[0] = 0
        objs = ndi.find_objects(cl)
        order = [i for i in np.argsort(sizes)[::-1][:8] if sizes[i] * vox >= 0.03]
        cards = []
        for rank, i in enumerate(order):
            s = objs[i - 1]
            comp = cl[s] == i
            pts = np.argwhere(comp)
            p = pts[len(pts) // 2] + [q.start for q in s]
            fr = np.bincount(old[s][comp], minlength=8)
            to = np.bincount(new[s][comp], minlength=8)
            changes.append({"id": f"{case}:c{rank}", "point": [int(x) for x in p], "cm3": round(float(sizes[i]) * vox, 3),
                            "from": {NAMES[c]: round(float(fr[c]) * vox, 3) for c in range(8) if fr[c]},
                            "to": {NAMES[c]: round(float(to[c]) * vox, 3) for c in range(8) if to[c]},
                            "extent_mm": [round((q.stop - q.start) * zz, 1) for q, zz in zip(s, zo)]})
            cards.append(card(ct, old, new, p, s, zo, lo, hi, changes[-1]))
        del cl
        if cards:
            Image.fromarray(np.vstack(cards)).save(OUT / "img" / f"{case}_chg.jpg", "JPEG", quality=80, optimize=True)
    th, tw = ct_t[0].shape
    doc = {"case": case, "kind": "log" if is_log else "gold", "zooms": zo, "n_slices": n, "valid": [z0, z1],
           "crop": {"x": list(bx), "y": list(by)}, "tile": [tw, th], "cols": COLS, "z": [int(z) for z in zs],
           "window": [round(lo), round(hi)], "long": {"rows": [long_ct[0].shape[0], long_ct[1].shape[0]],
                                                      "width": int(wmax), "z_step": step, "cx": int(cx), "cy": int(cy)},
           "labels": {"new": new_sp, "old": old_sp, "long_new": long_new, "long_old": long_old},
           "changes": changes, "card": [CARD_W, CARD_H],
           "changed_cm3": round(float(ch.sum()) * vox, 3)}
    (OUT / "cases" / f"{case}.js").write_text(f"window.REVIEW_CASE({json.dumps(case)}, {json.dumps(doc)});\n")
    print(case, "changes", len(changes), doc["changed_cm3"], "cm3", flush=True)


CARD_W, CARD_H = 1200, 520


def card(ct, old, new, p, s, zo, lo, hi, info):
    """A before/after view of one change: rows CT / 2026-10-13 / new; columns: cross-section, two planes along the
    log. Returns an RGB array CARD_H x CARD_W."""
    X, Y, Z = (int(v) for v in p)
    H = int(min(max(30, 0.9 * max(s[0].stop - s[0].start, s[1].stop - s[1].start)), 150))
    HZ = int(min(max(90, 0.8 * (s[2].stop - s[2].start)), 450))
    xs, ys, zs = slice(max(X - H, 0), X + H), slice(max(Y - H, 0), Y + H), slice(max(Z - HZ, 0), Z + HZ)
    planes = [(lambda v: v[xs, ys, Z].T, 1.0, f"cross-section z={Z}"),
              (lambda v: v[X, ys, zs], zo[1] / zo[2], f"along the log, x={X}"),
              (lambda v: v[xs, Y, zs], zo[0] / zo[2], f"along the log, y={Y}")]
    fig = plt.figure(figsize=(CARD_W / 100, CARD_H / 100), dpi=100)
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1.6, 1.6], left=0.06, right=0.995, top=0.93, bottom=0.01,
                          wspace=0.04, hspace=0.06)
    for j, (f, asp, title) in enumerate(planes):
        c = f(ct)
        for r, lab in enumerate([None, old, new]):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(c, cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest", aspect=asp)
            if lab is not None:
                lv = f(lab)
                o = PAL[lv].copy()
                ax.imshow(o, origin="lower", interpolation="nearest", aspect=asp)
                if r == 2:
                    d = f(old) != lv
                    if d.any():
                        ax.contour(d, levels=[0.5], colors="#ffd400", linewidths=0.7, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(["CT", "13 Oct", "new"][r], fontsize=8)
    to = max(info["to"], key=info["to"].get)
    fr = max(info["from"], key=info["from"].get)
    fig.suptitle(f"{info['id']}: {info['cm3']:.2f} cm3, {fr} -> {to}", fontsize=9, x=0.06, ha="left")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


if __name__ == "__main__":
    main()
