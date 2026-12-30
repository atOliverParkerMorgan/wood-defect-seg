"""The author's (and Claude's) pins near a point (round 11): before calling a label a mistake, see who set it.

    python pins_near.py CASE x,y,z [R_MM=15] [DZ=40]      (cwd: the data repo; reads data/annotation/human_review2)

Lists the pins of CASE (pins.load: every export, minus the deleted ones) with any point or drawn voxel within R_MM in
the cross-section and DZ slices along the log: id, target class, distance, comment. Also Claude's pins
(pins_claude_*.json) and edits (configs/edits.json) of the case.
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P


def pin_points(pin):
    pts = []
    rad = P._radial(pin)
    for part in P.parts(pin):
        v = np.asarray(part["pts"], float).reshape(-1, 2)
        if rad:
            cx, cy, th = rad
            for s, z in v:
                pts.append((cx + s * np.cos(th), cy + s * np.sin(th), z))
        else:
            for x, y in v:
                pts.append((x, y, pin.get("z", 0)))
    if not pts and "x" in pin:
        pts.append((pin["x"], pin["y"], pin["z"]))
    return np.asarray(pts, float)


def main(case, pt, r_mm=15.0, dz=40):
    x, y, z = (float(v) for v in pt.split(","))
    r = float(r_mm) / 0.77
    found = []
    for pin in P.load(case):
        q = pin_points(pin)
        if not len(q):
            continue
        d = np.hypot(q[:, 0] - x, q[:, 1] - y)
        ok = (d <= r) & (np.abs(q[:, 2] - z) <= float(dz))
        if ok.any():
            found.append((float(d[ok].min()) * 0.77, pin))
    for d, pin in sorted(found, key=lambda t: t[0]):
        print(f"{d:5.1f} mm  {pin['id']}  target={pin.get('target')}  view={pin.get('view')}  z={pin.get('z')}  "
              f"release={pin.get('release')}  comment={str(pin.get('comment') or '')[:100]!r}")
    if not found:
        print("no pins within", r_mm, "mm and", dz, "slices")
    ed = json.loads(Path(P.__file__).resolve().parents[3].joinpath("configs/edits.json").read_text())
    for e in ed.get("edits", []):
        if e.get("case") == case:
            print("edit", e["id"], e["op"], e.get("point") or e.get("box"), "->", e["to"])


if __name__ == "__main__":
    main(*sys.argv[1:])
