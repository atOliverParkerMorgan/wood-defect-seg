"""Dry run of annotation.voids on the released final labels of one log (read-only): stats and before/after views of
the biggest changes. python void_dry.py <index>  (cwd: the data repo; code: PYTHONPATH=worktree/src)
-> ~/review_probe/dry/<case>.json, <case>_chg<k>.png"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wood_seg.annotation import background, voids, volumes

OUT = Path.home() / "review_probe" / "dry"
PAL = np.array([[0, 0, 0, 0], [.2, .8, .2, .12], [.95, .6, .1, .5], [.6, .2, .85, .75], [.6, .4, .2, .4],
                [1, 0, 0, .75], [0, .5, 1, .9], [.5, .5, .5, .3]])


def main():
    root = Path("data/annotation/cases")
    case = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[int(sys.argv[1])]
    d = root / case
    meta = json.loads((d / "meta.json").read_text())
    lv = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8)
    lab, zo = lv.data, [float(z) for z in lv.zooms]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(d / "bark" / "layer.nii.gz", np.uint8).data
    axis = int(meta["axis"])
    thr = background.air_threshold(ct)
    log, mat, pieces, has = background.log_masks(ct, axis, zo, thr)
    del mat, pieces
    region = np.zeros(lab.shape, bool)
    for z in np.flatnonzero(has):
        background.slice_of(region, axis, z)[...] = True
    inside = log & region & (lab != 7)
    del log, region
    rul = voids.load_rulings(voids.RULINGS).get(case, [])
    out, st = voids.apply(lab, ct, inside, zo, thr, layer=layer, rulings=rul)
    vox = float(np.prod(zo)) / 1e3
    ch = out != lab
    pairs, cnt = np.unique(np.stack([lab[ch], out[ch]]), axis=1, return_counts=True)
    doc = {"case": case, "thr": thr, "stats_cm3": {k: round(v * vox, 3) for k, v in st.items() if isinstance(v, int) and k != "components"},
           "components": st["components"], "rulings": st["rulings"], "big": st["big"],
           "changes_cm3": {f"{a}->{b}": round(int(n) * vox, 3) for a, b, n in zip(pairs[0], pairs[1], cnt)}}
    OUT.mkdir(parents=True, exist_ok=True)
    # biggest changed components (26-conn) for views
    cl, k = ndi.label(ch, np.ones((3, 3, 3), bool))
    sizes = np.bincount(cl.ravel())
    sizes[0] = 0
    objs = ndi.find_objects(cl)
    views = []
    for rank, i in enumerate(np.argsort(sizes)[::-1][:10]):
        if sizes[i] * vox < 0.05:
            break
        s = objs[i - 1]
        pts = np.argwhere(cl[s] == i)
        p = pts[len(pts) // 2] + [q.start for q in s]
        to = int(np.bincount(out[s][cl[s] == i]).argmax())
        views.append({"rank": rank, "point": [int(x) for x in p], "cm3": round(float(sizes[i]) * vox, 3), "to": to,
                      "bbox": [[q.start, q.stop] for q in s]})
        render(case, ct, lab, out, p, s, zo, rank, to, float(sizes[i]) * vox)
    doc["views"] = views
    (OUT / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("case", "stats_cm3", "changes_cm3")}), flush=True)


def render(case, ct, a, b, p, s, zo, rank, to, cm3):
    X, Y, Z = (int(v) for v in p)
    H = int(min(max(40, 0.8 * max(s[0].stop - s[0].start, s[1].stop - s[1].start)), 160))
    HZ = int(min(max(120, 0.7 * (s[2].stop - s[2].start)), 500))
    xs, ys, zs = slice(max(X - H, 0), X + H), slice(max(Y - H, 0), Y + H), slice(max(Z - HZ, 0), Z + HZ)
    planes = [("z", lambda v: v[xs, ys, Z].T, 1.0), ("x", lambda v: v[X, ys, zs], zo[1] / zo[2]),
              ("y", lambda v: v[xs, Y, zs], zo[0] / zo[2])]
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1.5, 1.5])
    names = {0: "Background", 1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect"}
    for j, (nm, f, asp) in enumerate(planes):
        c = f(ct)
        for r, (t, l) in enumerate([("CT", None), ("release", f(a)), ("after the void step", f(b))]):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(c, cmap="gray", vmin=-1024, vmax=300, origin="lower", interpolation="nearest", aspect=asp)
            if l is not None:
                o = PAL[l].copy()
                o[(l == 0)] = [1, 0, 1, .0]
                ins = (l == 0) & (f(np.asarray(a) != 0) if False else True)
                ax.imshow(o, origin="lower", interpolation="nearest", aspect=asp)
                diff = f(a) != f(b)
                if r == 2 and diff.any():
                    ax.contour(diff, levels=[0.5], colors="yellow", linewidths=0.6, origin="lower")
            ax.axis("off")
            ax.set_title(f"{case} change {rank} ({cm3:.2f} cm3 -> {names.get(to, to)}): {nm}-plane {t}", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{case}_chg{rank}.png", dpi=50)
    plt.close(fig)


if __name__ == "__main__":
    main()
