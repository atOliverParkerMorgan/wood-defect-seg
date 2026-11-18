"""Crops at points of a log for a look: the cross-section and a plane along the log (through the point, along x), of
the CT, the labels and the models' consensus.

python scripts/review2/crops_at.py LABELS.nii.gz CASE OUT.npz x,y,z [x,y,z ...]    (cwd: the data repo)
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes

H = 48          # half size in voxels (in-plane)
HZ = 80         # half length along the log on the longitudinal plane


def crop2(a, c0, c1, h0, h1):
    out = np.zeros((2 * h0, 2 * h1), a.dtype)
    s0, s1 = max(c0 - h0, 0), max(c1 - h1, 0)
    e0, e1 = min(c0 + h0, a.shape[0]), min(c1 + h1, a.shape[1])
    out[s0 - (c0 - h0):e0 - (c0 - h0), s1 - (c1 - h1):e1 - (c1 - h1)] = a[s0:e0, s1:e1]
    return out


def boundary_points(lab, z, n=6):
    """*n* points on the bark/wood boundary of slice *z*, evenly around the log (for a look at undrawn stretches)."""
    from scipy import ndimage as ndi
    L = np.asarray(lab[:, :, z])
    edge = (L == 1) & ndi.binary_dilation(L == 4)
    pts = np.argwhere(edge)
    if not len(pts):
        return []
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    out = []
    for t in np.linspace(-np.pi, np.pi, n, endpoint=False):
        i = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - t))))))
        out.append((int(pts[i, 0]), int(pts[i, 1]), z))
    return out


def angle_point(lab, z, deg):
    """The bark/wood boundary point of slice *z* in the direction *deg* of `bark.refine`'s polar frame (rows ~ sin)."""
    from scipy import ndimage as ndi
    L = np.asarray(lab[:, :, z])
    edge = (L == 1) & ndi.binary_dilation(L == 4)
    pts = np.argwhere(edge)
    if not len(pts):
        return []
    c = np.array(ndi.center_of_mass(L > 0))
    t = np.radians(deg)
    ang = np.arctan2(pts[:, 0] - c[0], pts[:, 1] - c[1])
    i = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - t))))))
    return [(int(pts[i, 0]), int(pts[i, 1]), z)]


def main(path, case, out, pts):
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    assert int(meta["axis"]) == 2
    lab = volumes.load(path, np.uint8).data
    pts = [q for p in pts for q in (
        (angle_point(lab, int(p[1:].split(":")[0]), float(p.split(":")[1])) if p.startswith("a")
         else boundary_points(lab, int(p[1:]))) if isinstance(p, str) else [p])]
    ct = volumes.load(meta["ct"]).data
    cons = volumes.load(d / "consensus.nii.gz", np.uint8).data
    rec = {k: [] for k in ("ct_x", "lab_x", "cons_x", "ct_l", "lab_l", "cons_l")}
    for x, y, z in pts:
        for key, vol in (("ct", ct), ("lab", lab), ("cons", cons)):
            rec[key + "_x"].append(crop2(np.asarray(vol[:, :, z]), x, y, H, H))
            rec[key + "_l"].append(crop2(np.asarray(vol[x, :, :]), y, z, H, HZ))
    np.savez_compressed(out, pts=np.array(pts), zooms=np.array(meta["zooms"], float),
                        **{k: np.stack(v) for k, v in rec.items()})
    print(out, len(pts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3],
         [p if p[0] in "ab" else tuple(int(v) for v in p.split(",")) for p in sys.argv[4:]])   # bZ / aZ:DEG
