"""Round 7: crops of the author's new drawings (one release's pins) on the released labels, and what the labels say
inside each drawing.

python scripts/review2/round7_crops.py PINS.json RELEASE_LOGS_DIR OUT_DIR RELEASE CASE...   (repo root, compute node)

Per case OUT_DIR/<case>.npz with, per pin n: ct_<n>, lab_<n>, mask_<n> (the drawn voxels: filled outlines with the
page's arithmetic, `pins.area`, and lines), cons_<n> (the models' consensus where the case has one), box_<n>
(x0, y0, z); and one JSON line per pin on stdout: case, n, target, the label histogram inside the drawing and the
share that already has the target class.
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P
from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of

MARGIN = 28
MIN_HALF = 40
NAMES = {0: "bg", 1: "wood", 2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect", 7: "ign"}


def drawn(pin, shape):
    m = np.zeros(shape, bool)
    for part in P.parts(pin):
        pts = part["pts"]
        if part.get("fill") and len(pts) >= 3:
            x, y = P.area(pts)
        else:
            v = np.asarray(pts, float).reshape(-1, 2)
            seg = [v[:1]]
            for a, b in zip(v[:-1], v[1:]):
                k = int(max(abs(b - a).max(), 1))
                seg.append(a + (b - a) * (np.arange(1, k + 1)[:, None] / k))
            w = np.rint(np.concatenate(seg)).astype(int)
            x, y = w[:, 0], w[:, 1]
        ok = (x >= 0) & (y >= 0) & (x < shape[0]) & (y < shape[1])
        m[x[ok], y[ok]] = True
    if not m.any():
        m[int(pin["x"]), int(pin["y"])] = True
    return m


def main(pins_json, logs_dir, out_dir, release, cases):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    allp = json.loads(Path(pins_json).read_text())["pins"]
    for case in cases:
        mine = [p for p in allp if p["case"] == case and p.get("release") == release and p.get("view", "x") == "x"]
        if not mine:
            continue
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        ax = int(meta["axis"])
        ct = volumes.load(meta["ct"]).data
        lab = volumes.load(Path(logs_dir) / f"{case}.nii.gz", np.uint8).data
        cons = volumes.load(d / "consensus.nii.gz", np.uint8).data if (d / "consensus.nii.gz").exists() else None
        res = {}
        for p in mine:
            z = int(p["z"])
            L = np.asarray(slice_of(lab, ax, z))
            m = drawn(p, L.shape)
            xs, ys = np.nonzero(m)
            cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
            h = max(MIN_HALF, (xs.max() - xs.min()) // 2 + MARGIN, (ys.max() - ys.min()) // 2 + MARGIN)
            x0, x1 = max(cx - h, 0), min(cx + h, L.shape[0])
            y0, y1 = max(cy - h, 0), min(cy + h, L.shape[1])
            n = p["n"]
            res[f"ct_{n}"] = np.asarray(slice_of(ct, ax, z))[x0:x1, y0:y1].astype(np.float32)
            res[f"lab_{n}"] = L[x0:x1, y0:y1]
            res[f"mask_{n}"] = m[x0:x1, y0:y1]
            if cons is not None:
                res[f"cons_{n}"] = np.asarray(slice_of(cons, ax, z))[x0:x1, y0:y1]
            res[f"box_{n}"] = np.array([x0, y0, z])
            inside = L[m]
            hist = {NAMES[k]: int(c) for k, c in enumerate(np.bincount(inside, minlength=8)) if c}
            tgt = P.NAMES[p["target"]] if p.get("target") else None
            print(json.dumps({"case": case, "n": n, "target": p.get("target"), "vox": int(m.sum()), "labels": hist,
                              "holds_frac": round(float((inside == tgt).mean()), 3) if tgt is not None else None,
                              "fill": any(q.get("fill") for q in P.parts(p))}), flush=True)
        np.savez_compressed(out / f"{case}.npz", **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
