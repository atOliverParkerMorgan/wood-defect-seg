"""Claude's own corrections as pins (round 7: the manual review of logs the author did not draw on).

python scripts/review2/claude_pins.py FIXES.json OUT_PINS.json      (repo root, compute node)

FIXES.json: a list of {"case", "x", "y", "z", "target", "why", "source": "click" | "models", "cls": <class id>,
"scope": "log" (optional)}. "click" makes a point pin (the pin rules take the piece, as for the author's clicks);
"models" makes an area pin of the models' consensus region of class *cls* containing (x, y) on slice z (its outline,
the page's even-odd fill), optionally grown along the log ("scope": "log", `pins.grow_knot` for Knot). Every pin gets
author "claude", release "claude-r7" and the reason, and applies before the author's pins (`pins.order`), so an
author's pin always wins.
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


def main(fixes_path, out_path):
    fixes = json.loads(Path(fixes_path).read_text())
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    pins, cons_cache = [], {}
    for k, f in enumerate(fixes, start=1):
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
