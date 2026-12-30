"""Candidate insect galleries in the outer shell of a log that the labels leave as Healthy wood (round 12, DUB_36).

A gallery is a tunnel of air (or loose frass) 1-4 mm across in the sapwood under the bark. Its core is clearly darker
than any sound tissue of the band (the band's wood: 1st percentile about -700 HU), with a partial-volume rim.

core  : CT < CORE, label Healthy wood, inside the shell (DEPTH_MM under the log's outline, not Bark), z in range
pieces: 26-connected cores of at least MIN_VOX voxels
rim   : wood voxels with CT < RIM within one voxel of a kept core
Writes npy/<case>_gal.npy (uint8: 1 core, 2 rim) and a csv of pieces.

python galleries.py CASE z0 z1
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

R = Path(__file__).resolve().parents[1]
CORE = -780.0
RIM = -600.0
DEPTH_MM = 35.0
MIN_VOX = 8
CHUNK = 96
PAD = 8


def run(case, z0, z1, labels=None):
    ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
    lab = np.load(labels or R / "npy" / f"{case}_lab.npy", mmap_mode="r")
    sp = 0.756 if case == "DUB_36" else 0.678
    out = np.lib.format.open_memmap(R / "npy" / f"{case}_gal.npy", mode="w+", dtype=np.uint8, shape=lab.shape)
    rows = []
    for a in range(z0, z1, CHUNK):
        b = min(a + CHUNK, z1)
        lo, hi = max(a - PAD, z0), min(b + PAD, z1)
        c = np.asarray(ct[:, :, lo:hi]).astype(np.float32)
        l = np.asarray(lab[:, :, lo:hi])
        zone = np.zeros(l.shape, bool)
        for k in range(l.shape[2]):
            log = ndi.binary_fill_holes(ndi.binary_closing(c[:, :, k] > -628, iterations=3))
            d = ndi.distance_transform_edt(log) * sp
            zone[:, :, k] = (d > 0.5) & (d < DEPTH_MM)
        core = zone & (l == 1) & (c < CORE)
        st = ndi.generate_binary_structure(3, 3)
        cl, n = ndi.label(core, st)
        if n:
            sizes = np.bincount(cl.ravel(), minlength=n + 1)
            keep = sizes >= MIN_VOX
            keep[0] = False
            core = keep[cl]
        rim = ndi.binary_dilation(core, st) & ~core & (l == 1) & (c < RIM)
        m = np.zeros(l.shape, np.uint8)
        m[core] = 1
        m[rim] = 2
        sl = slice(a - lo, a - lo + (b - a))
        out[:, :, a:b] = m[:, :, sl]
        print(a, b, int(core[:, :, sl].sum()), int(rim[:, :, sl].sum()), flush=True)
    out.flush()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
