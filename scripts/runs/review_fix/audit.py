"""A blind audit of the final labels on the 31 logs: the same protocol as the user's random audit of 2026-10-07
(30 objects per class, keep / delete / relabel), now on the rebuilt labels, so the two precisions compare.

python audit.py components <log index>   -> ~/review_fix/audit/comp/<log>.json   (objects of knot, rot, crack, insect)
python audit.py sample                   -> ~/review_fix/audit/items.json        (30 per class, seed 20261019)
python audit.py render <log index>       -> ~/review_fix/page/img/audit_<log>.jpg + ~/review_fix/audit/cards/<log>.json
An object is a 26-connected component of one class inside the valid slice range, of at least MIN_MM3. Objects are
drawn uniformly (each object counts once, as the components of the earlier audit did).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

REPO = Path.home() / "wood-defect-seg"
AUD = Path.home() / "review_fix" / "audit"
IMG = Path.home() / "review_fix" / "page" / "img"
CLASSES = {2: "Knot", 3: "Rot", 5: "Crack", 6: "Insect damage"}
PER_CLASS, MIN_MM3, SEED = 30, 2.0, 20261019
CARD_W, CARD_H = 1200, 430


def logs():
    root = REPO / "data/annotation/cases"
    return sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())


def load(p, dtype):
    import nibabel as nib

    img = nib.load(str(p))
    return np.asarray(img.dataobj, dtype), [float(z) for z in img.header.get_zooms()[:3]]


def components(i):
    case = logs()[i]
    lab, zo = load(REPO / "data/annotation/cases" / case / "final" / f"{case}.nii.gz", np.uint8)
    vox = float(np.prod(zo))
    out = []
    for c in CLASSES:
        cl, k = ndi.label(lab == c, np.ones((3, 3, 3), bool))
        if not k:
            continue
        sizes = np.bincount(cl.ravel())
        for j, s in enumerate(ndi.find_objects(cl), start=1):
            if s is None or sizes[j] * vox < MIN_MM3:
                continue
            pts = np.argwhere(cl[s] == j)
            p = pts[len(pts) // 2] + [q.start for q in s]
            out.append({"id": f"{case}:{c}:{j}", "case": case, "cls": c, "mm3": round(float(sizes[j]) * vox, 1),
                        "point": [int(x) for x in p], "bbox": [[q.start, q.stop] for q in s]})
        del cl
    (AUD / "comp").mkdir(parents=True, exist_ok=True)
    (AUD / "comp" / f"{case}.json").write_text(json.dumps(out))
    print(case, {CLASSES[c]: sum(1 for o in out if o["cls"] == c) for c in CLASSES}, flush=True)


def sample():
    objs = []
    for f in sorted((AUD / "comp").glob("*.json")):
        objs += json.loads(f.read_text())
    rng = random.Random(SEED)
    items = []
    for c in CLASSES:
        pool = [o for o in objs if o["cls"] == c]
        pick = rng.sample(pool, min(PER_CLASS, len(pool)))
        items += sorted(pick, key=lambda o: (o["case"], o["id"]))
        print(CLASSES[c], len(pool), "objects ->", len(pick), flush=True)
    order = list(range(len(items)))
    rng.shuffle(order)                       # shown in a shuffled order, so the class is not given away by position
    for n, k in enumerate(order):
        items[k]["n"] = n
    (AUD / "items.json").write_text(json.dumps(items, indent=1))


def render(i):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    case = logs()[i]
    items = [o for o in json.loads((AUD / "items.json").read_text()) if o["case"] == case]
    (AUD / "cards").mkdir(parents=True, exist_ok=True)
    if not items:
        (AUD / "cards" / f"{case}.json").write_text("[]")
        return
    meta = json.loads((REPO / "data/annotation/cases" / case / "meta.json").read_text())
    ct, zo = load(REPO / meta["ct"], np.int16)
    lab, _ = load(REPO / "data/annotation/cases" / case / "final" / f"{case}.nii.gz", np.uint8)
    pal = np.array([[0, 0, 0, 0], [.2, .8, .2, .1], [.95, .6, .1, .45], [.6, .2, .85, .65], [.6, .4, .2, .35],
                    [1, 0, 0, .65], [0, .5, 1, .8], [.5, .5, .5, .3]])
    cards = []
    for k, o in enumerate(items):
        s = tuple(slice(a, b) for a, b in o["bbox"])
        c = o["cls"]
        sel = np.zeros(lab.shape, bool)
        cl, _ = ndi.label(lab[s] == c, np.ones((3, 3, 3), bool))
        p = tuple(int(v) - q.start for v, q in zip(o["point"], s))
        sel[s] = cl == cl[p]
        X, Y, Z = o["point"]
        H = int(min(max(28, 0.9 * max(s[0].stop - s[0].start, s[1].stop - s[1].start)), 140))
        HZ = int(min(max(80, 0.8 * (s[2].stop - s[2].start)), 400))
        xs, ys, zs = slice(max(X - H, 0), X + H), slice(max(Y - H, 0), Y + H), slice(max(Z - HZ, 0), Z + HZ)
        win = [float(np.percentile(ct[xs, ys, Z], 1)), float(np.percentile(ct[xs, ys, Z], 99.5))]
        planes = [(lambda v: v[xs, ys, Z].T, 1.0, "cross-section"), (lambda v: v[X, ys, zs], zo[1] / zo[2], "along the log"),
                  (lambda v: v[xs, Y, zs], zo[0] / zo[2], "along the log, at right angles")]
        fig = plt.figure(figsize=(CARD_W / 100, CARD_H / 100), dpi=100)
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.6, 1.6], left=0.01, right=0.995, top=0.93, bottom=0.01,
                              wspace=0.04, hspace=0.05)
        for j, (f, asp, title) in enumerate(planes):
            for r in range(2):
                ax = fig.add_subplot(gs[r, j])
                ax.imshow(f(ct), cmap="gray", vmin=win[0], vmax=win[1], origin="lower", interpolation="nearest", aspect=asp)
                if r == 1:
                    ax.imshow(pal[f(lab)], origin="lower", interpolation="nearest", aspect=asp)
                    m = f(sel)
                    if m.any():
                        ax.contour(m, levels=[0.5], colors="#ffd400", linewidths=1.0, origin="lower")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=8)
        fig.suptitle(f"audit item {o['n'] + 1}", fontsize=9, x=0.01, ha="left")
        fig.canvas.draw()
        cards.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
        o["card"] = k
    IMG.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(cards)).save(IMG / f"audit_{case}.jpg", "JPEG", quality=80, optimize=True)
    (AUD / "cards" / f"{case}.json").write_text(json.dumps(items))
    print(case, len(items), "cards", flush=True)


if __name__ == "__main__":
    {"components": lambda: components(int(sys.argv[2])), "sample": sample,
     "render": lambda: render(int(sys.argv[2]))}[sys.argv[1]]()
