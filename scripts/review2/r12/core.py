"""Decay envelope of DUB_36's core and the Crack inside it (round 12).

Automatic part, per cross-section: the Rot, grown DIL_MM and closed over CLOSE_MM, holes filled (the decayed tissue
between the cavities and fissures of the column), then the union over +-ZPAD slices so a fissure between two rot slices
is inside. Hand part: polygons per keyframe (frames.json, the edits' "area" format), interpolated by signed distance.
Output npy/CASE_core.npy: 1 envelope.

python core.py CASE [frames.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

R = Path(__file__).resolve().parents[1]
DIL_MM = 4.0
MIN_PIECE = 30
CORE_MM = 60.0
CLOSE_MM = 8.0
ZPAD = 4
AUTO_END = 1200          # past this the decay column has little Rot: hand polygons (frames.json)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def auto(lab, sp):
    nz = lab.shape[2]
    env = np.zeros(lab.shape, bool)
    d1, d2 = disk(int(round(DIL_MM / sp))), disk(int(round(CLOSE_MM / sp)))
    for z in range(min(nz, AUTO_END)):
        l2 = np.asarray(lab[:, :, z])
        rot = l2 == 3
        logm = (l2 > 0) & (l2 < 7)
        if not logm.any():
            continue
        cx, cy = ndi.center_of_mass(logm)
        if rot.sum() < 20:
            continue
        x0, x1 = np.nonzero(rot.any(1))[0][[0, -1]]
        y0, y1 = np.nonzero(rot.any(0))[0][[0, -1]]
        p = 30
        bx, by = slice(max(x0 - p, 0), x1 + p), slice(max(y0 - p, 0), y1 + p)
        r = rot[bx, by]
        lb, n = ndi.label(r, np.ones((3, 3), bool))
        if n:
            big = np.bincount(lb.ravel(), minlength=n + 1) >= MIN_PIECE
            big[0] = False
            com = np.array(ndi.center_of_mass(r, lb, range(1, n + 1))) + [bx.start, by.start]
            near = np.hypot(com[:, 0] - cx, com[:, 1] - cy) * sp <= CORE_MM
            big[1:] &= near
            r = big[lb]
        if not r.any():
            continue
        e = ndi.binary_dilation(r, d1)
        from skimage.morphology import convex_hull_image
        e = convex_hull_image(e)
        X, Y = np.ogrid[bx.start:bx.start + e.shape[0], by.start:by.start + e.shape[1]]
        e &= np.hypot(X - cx, Y - cy) * sp <= CORE_MM + 10
        env[bx, by, z] = e
    out = env.copy()
    for k in range(1, ZPAD + 1):
        out[:, :, k:] |= env[:, :, :-k]
        out[:, :, :-k] |= env[:, :, k:]
    out[:, :, AUTO_END:] = False
    return out


def hand(frames_path, shape):
    sys.path.insert(0, str(Path.home() / "wood-defect-seg-d36" / "src"))
    from wood_seg.annotation import edits
    doc = json.loads(Path(frames_path).read_text())
    m = np.zeros(shape, bool)
    for e in doc:
        b, M = edits.area_mask(e, shape)
        m[b] |= M
    return m


if __name__ == "__main__":
    case = sys.argv[1]
    lab = np.load(R / "npy" / f"{case}_lab.npy", mmap_mode="r")
    sp = 0.756 if case == "DUB_36" else 0.678
    env = auto(lab, sp)
    if len(sys.argv) > 2:
        env |= hand(sys.argv[2], lab.shape)
    np.save(R / "npy" / f"{case}_core.npy", env.astype(np.uint8))
    print("envelope voxels", int(env.sum()))
