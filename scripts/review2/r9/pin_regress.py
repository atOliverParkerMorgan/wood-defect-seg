"""Did anything in this round take a pin's class away where the pin asked for it? Per log, the voxels each pin is judged
on (a click or a line's points: the voxel and its in-plane neighbours; an area: its voxels on the slice or plane it was
drawn on), and of those the ones that had the pin's class in the release and do not have it in the rebuilt labels
(lost) or gained it. A pin's "ok" in pins.json is computed inside the pins step, before Claude's edits and the clean-up
after the pins; this checks the released result itself, from every step.

    python pin_regress.py OUT.json CASE [CASE ...]      (cwd: the data repo; compute node)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P
from wood_seg.annotation import volumes

REL = Path(os.environ.get("REL", "data/release/final_labels_2026-11-26/logs"))


def footprint(pin, shape, half, zooms):
    """[(record id, class, (xs, ys, zs))] of the voxels each part of the pin is judged on."""
    out = []
    for q in P.points(pin):
        if q.get("parts") and not q.get("stroke_of") and P.parts(q):
            continue                                   # a drawn pin whose parts are all areas: below
        T = P.NAMES[q["target"]]
        x, y, z = int(q["x"]), int(q["y"]), int(q["z"])
        xs, ys = np.meshgrid(np.arange(x - 1, x + 2), np.arange(y - 1, y + 2), indexing="ij")
        xs, ys = xs.ravel(), ys.ravel()
        ok = (xs >= 0) & (ys >= 0) & (xs < shape[0]) & (ys < shape[1]) & (0 <= z < shape[2])
        out.append((q["id"], T, (xs[ok], ys[ok], np.full(int(ok.sum()), z))))
    for k, part in enumerate(P.parts(pin)):
        if not part.get("fill"):
            continue
        name = part.get("target") or pin["target"]
        T = P.NAMES[name]
        _, J = P._area_voxels(pin, part, T, half, shape, zooms)
        out.append((f"{pin['id']}#{k}", T, J))
    return out


def main(out, cases):
    res = {}
    for case in cases:
        d = Path("data/annotation/cases") / case
        rel = volumes.load(REL / f"{case}.nii.gz", np.uint8)
        new = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        R = rel.data
        half = P.reach(d, R.shape[2])
        rows, n_rec = [], 0
        for pin in P.load(case):
            for rid, T, (xs, ys, zs) in footprint(pin, R.shape, half, rel.zooms):
                n_rec += 1
                if not len(xs):
                    continue
                r, f = R[xs, ys, zs], new[xs, ys, zs]
                lost = int(((r == T) & (f != T)).sum())
                gained = int(((r != T) & (f == T)).sum())
                if lost:
                    to = np.bincount(f[(r == T) & (f != T)], minlength=8)
                    rows.append({"id": rid, "author": pin.get("author", "author"), "target": int(T), "lost": lost,
                                 "gained": gained, "of": int(len(xs)), "lost_to": {int(i): int(to[i]) for i in np.flatnonzero(to)},
                                 "z": int(np.median(zs))})
        res[case] = {"records": n_rec, "with_loss": len(rows), "lost_vox": sum(r["lost"] for r in rows), "rows": rows}
        print(case, "records", n_rec, "with loss", len(rows), "voxels", res[case]["lost_vox"], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
