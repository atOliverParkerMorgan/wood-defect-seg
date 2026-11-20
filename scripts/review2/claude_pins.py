"""Claude's own corrections as pins (round 7: the manual review of logs the author did not draw on).

python scripts/review2/claude_pins.py FIXES.json OUT_PINS.json      (repo root, compute node)

FIXES.json: a list of {"case", "x", "y", "z", "target", "why", "source": "click" | "models", "cls": <class id>,
"scope": "log" (optional), "z_range": [z0, z1, step] (optional, "models" only)}. "click" makes a point pin (the pin
rules take the piece, as for the author's clicks); "models" makes an area pin of the models' consensus region of class
*cls* containing (x, y) on slice z (its outline, the page's even-odd fill), optionally grown along the log ("scope":
"log", `pins.grow_knot` for Knot). With "z_range", one such area every *step* slices from z0 to z1, each the models'
region on its own slice, followed from slice z outwards (the region overlapping the one before; a defect area reaches
`pins.AREA_SLICES` each way, so a step of twice that leaves no gap). Every pin gets author "claude", release
"claude-r7" and the reason, and applies before the author's pins (`pins.order`), so an author's pin always wins.

Round 7: DUB_13's knot cone grown with "scope": "log" leaked through wood barely darker than the knot (a disc of the
same size 60 slices on, across intact rings); the models' region per slice follows the cone.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of


def outline(mask: np.ndarray):
    from skimage import measure

    cs = measure.find_contours(np.pad(mask, 1).astype(float), 0.5)
    c = max(cs, key=len) - 1
    pts = np.rint(c).astype(int)
    keep = np.ones(len(pts), bool)
    keep[1:] = (np.diff(pts, axis=0) != 0).any(axis=1)
    return pts[keep].tolist()


def _cons(case, cache):
    if case not in cache:
        meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
        cache[case] = (int(meta["axis"]), volumes.load(Path("data/annotation/cases") / case / "consensus.nii.gz",
                                                       np.uint8).data)
    return cache[case]


def track(f, cache):
    """[(z, area part with "vox", x, y)] of the models' region of class f["cls"] on the slices of f["z_range"],
    followed from f["z"] both ways: on each slice the region that overlaps the one on the slice before."""
    ax, cons = _cons(f["case"], cache)
    z0, z1, step = (int(v) for v in f["z_range"])

    def region(z, prev):
        sl = np.asarray(slice_of(cons, ax, z)) == int(f["cls"])
        lab, _ = ndi.label(sl)
        if prev is None:
            i = lab[int(f["x"]), int(f["y"])]
        else:
            ids, n = np.unique(lab[prev & (lab > 0)], return_counts=True)
            i = int(ids[n.argmax()]) if len(ids) else 0
        return (lab == i) if i else None

    out = {}
    seed = region(int(f["z"]), None)
    if seed is None:
        print("no models' class", f["cls"], "at", f["case"], f["x"], f["y"], f["z"], file=sys.stderr)
        return []
    for zs in (range(int(f["z"]), z1 + 1), range(int(f["z"]), z0 - 1, -1)):
        prev = seed
        for z in zs:
            m = region(z, prev)
            if m is None:
                break
            prev = m
            if (z - z0) % step == 0:
                c = np.argwhere(m).mean(axis=0).round().astype(int)
                out[z] = ({"pts": outline(m), "fill": True, "vox": int(m.sum())}, int(c[0]), int(c[1]))
    return [(z, *out[z]) for z in sorted(out)]


def main(fixes_path, out_path):
    fixes = json.loads(Path(fixes_path).read_text())
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    pins, cons_cache = [], {}
    for k, f in enumerate(fixes, start=1):
        if f.get("z_range"):
            for j, (z, part, x, y) in enumerate(track(f, cons_cache)):
                pin = {"id": f"{f['case']}-c{k}-z{z}", "case": f["case"], "n": 1000 + 100 * k + j, "x": x, "y": y,
                       "z": z, "target": f["target"], "author": "claude", "release": "claude-r7", "created_at": now,
                       "view": "x", "comment": f["why"], "target_from": "Claude's manual review",
                       "parts": [part], "area_vox": part.pop("vox")}
                pins.append(pin)
                print(pin["id"], pin["target"], pin["area_vox"], flush=True)
            continue
        pin = {"id": f"{f['case']}-c{k}", "case": f["case"], "n": 1000 + k, "x": int(f["x"]), "y": int(f["y"]),
               "z": int(f["z"]), "target": f["target"], "author": "claude", "release": "claude-r7",
               "created_at": now, "view": "x", "comment": f["why"], "target_from": "Claude's manual review"}
        if f.get("scope"):
            pin["scope"] = f["scope"]
        if f.get("source") == "models":
            case = f["case"]
            if case not in cons_cache:
                meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
                cons_cache[case] = (int(meta["axis"]),
                                    volumes.load(Path("data/annotation/cases") / case / "consensus.nii.gz", np.uint8).data)
            ax, cons = cons_cache[case]
            sl = np.asarray(slice_of(cons, ax, int(f["z"]))) == int(f["cls"])
            lab, _ = ndi.label(sl)
            i = lab[int(f["x"]), int(f["y"])]
            if not i:
                print("no models' class", f["cls"], "at", f["case"], f["x"], f["y"], f["z"], file=sys.stderr)
                continue
            pin["parts"] = [{"pts": outline(lab == i), "fill": True}]
            pin["area_vox"] = int((lab == i).sum())
        pins.append(pin)
        print(pin["id"], pin["target"], pin.get("scope"), pin.get("area_vox", "click"), f["why"][:80], flush=True)
    Path(out_path).write_text(json.dumps({"exported_at": now, "author": "claude", "pins": pins}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
