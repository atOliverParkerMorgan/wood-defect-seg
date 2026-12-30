"""DUB_36, round 12 (2026-12-17): the author's three notes as exact label changes on the round-11 build.

"the middle part should be basically all rot not crack", "missing a lot of insect damage on the edges", "dark healthy
wood is illogically mistaken as bark sometimes". Steps, in this order, on npy/DUB_36_lab.npy (the round-11 build):

1 bark : Bark in the blocks of 1-degree columns whose bark is as dark as the dried band (median CT < -430, coherent
         over >= 3 deg and >= 10 slices; img/DUB_36_barkblocks.npy from barkcol.py) -> Healthy wood
2 core : Crack inside the decay envelope of the core (npy/DUB_36_core.npy from core.py: the convex hull of the core's
         rot per slice below z1200, hand polygons around the star-shake junction above) -> Rot; crack pieces under
         SMALL_CM3 with at least INSIDE of their voxels inside it -> Rot whole; above z1200 the decayed tissue around
         the junction (CT smoothed over 1.5 voxels < DECAY_HU, Healthy wood, touching the rot) -> Rot
3 insect: galleries in the shell (galleries.py rules on the labels after 1-2): dark cores (< -780) of >= 8 voxels with
         their rim (< -600), not pieces touching the outside air (surface slivers) or cracks (crack rims) -> Insect;
         and the seam between attached bark and the wood (seam.mask, as on the other dark-band logs) -> Insect

Writes npy/DUB_36_r12.npy (the labels after) and edits/DUB_36_r12_<step>.npz (x, y, z, to, was per step).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path.home() / "wood-defect-seg-d36" / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from pieces import components  # noqa: E402

R = Path(__file__).resolve().parents[1]
CASE = "DUB_36"
SP = (0.7558594, 0.7558594, 0.4)
SMALL_CM3 = 2.0
INSIDE = 0.6
DECAY_HU = -480.0
JUNCTION_Z = 1200
CORE, RIM, DEPTH_MM, MIN_VOX = -780.0, -600.0, 35.0, 8
CHUNK = 96


def changes(before, after, step):
    d = np.argwhere(before != after)
    to = after[tuple(d.T)]
    was = before[tuple(d.T)]
    (R / "edits").mkdir(exist_ok=True)
    np.savez_compressed(R / "edits" / f"{CASE}_r12_{step}.npz", x=d[:, 0].astype(np.uint16), y=d[:, 1].astype(np.uint16),
                        z=d[:, 2].astype(np.uint16), to=to.astype(np.uint8), was=was.astype(np.uint8))
    pairs = {}
    for w, t in zip(was.tolist(), to.tolist()):
        pairs[f"{w}->{t}"] = pairs.get(f"{w}->{t}", 0) + 1
    vc = float(np.prod(SP)) / 1e3
    print(step, {k: (v, round(v * vc, 2)) for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])}, flush=True)
    return d


def step_bark(lab, ct):
    fix = np.load(R / "npy" / f"{CASE}_barkfix.npy", mmap_mode="r")
    out = lab.copy()
    for z0 in range(0, lab.shape[2], 128):
        f = np.asarray(fix[:, :, z0:z0 + 128]) > 0
        sl = out[:, :, z0:z0 + 128]
        sl[f & (sl == 4)] = 1
    return out


def step_core(lab, ct):
    env = np.load(R / "npy" / f"{CASE}_core.npy", mmap_mode="r")
    out = lab.copy()
    # crack inside the envelope
    xyz = np.argwhere(lab == 5)
    inside = np.asarray(env[tuple(xyz.T)]) > 0
    n, pl = components(xyz.astype(np.int64), lab.shape)
    size = np.bincount(pl, minlength=n)
    ins = np.bincount(pl, weights=inside, minlength=n)
    whole = (size * float(np.prod(SP)) / 1e3 < SMALL_CM3) & (ins >= INSIDE * size)
    take = inside | whole[pl]
    out[tuple(xyz[take].T)] = 3
    # the decayed tissue at the junction, above JUNCTION_Z
    for z0 in range(JUNCTION_Z, lab.shape[2], CHUNK):
        z1 = min(z0 + CHUNK, lab.shape[2])
        lo, hi = max(z0 - 3, 0), min(z1 + 3, lab.shape[2])
        e = np.asarray(env[:, :, lo:hi]) > 0
        if not e.any():
            continue
        c = ndi.gaussian_filter(np.asarray(ct[:, :, lo:hi]).astype(np.float32), 1.5)
        L = out[:, :, lo:hi]
        cand = e & (L == 1) & (c < DECAY_HU)
        seed = e & (L == 3)
        lb, k = ndi.label(cand | seed, np.ones((3, 3, 3), bool))
        good = np.zeros(k + 1, bool)
        good[np.unique(lb[seed])] = True
        good[0] = False
        m = good[lb] & cand
        m[:, :, :z0 - lo] = False
        m[:, :, z1 - lo:] = False
        L[m] = 3
    return out


def shell_zone(ct2, sp):
    log = ndi.binary_fill_holes(ndi.binary_closing(ct2 > -628, iterations=3))
    d = ndi.distance_transform_edt(log) * sp
    return (d > 0.5) & (d < DEPTH_MM)


def step_insect(lab, ct):
    from wood_seg.annotation import seam
    out = lab.copy()
    nz = lab.shape[2]
    st = np.ones((3, 3, 3), bool)
    gal = np.zeros(lab.shape, bool)
    for a in range(0, nz, CHUNK):
        b = min(a + CHUNK, nz)
        lo, hi = max(a - 8, 0), min(b + 8, nz)
        c = np.asarray(ct[:, :, lo:hi]).astype(np.float32)
        L = lab[:, :, lo:hi]
        if not ((L > 0) & (L < 7)).any():
            continue
        zone = np.zeros(L.shape, bool)
        for k in range(L.shape[2]):
            if ((L[:, :, k] > 0) & (L[:, :, k] < 7)).any():
                zone[:, :, k] = shell_zone(c[:, :, k], SP[0])
        core = zone & (L == 1) & (c < CORE)
        cl, n = ndi.label(core, st)
        if n:
            keep = np.bincount(cl.ravel(), minlength=n + 1) >= MIN_VOX
            keep[0] = False
            core = keep[cl]
        rim = ndi.binary_dilation(core, st) & ~core & (L == 1) & (c < RIM)
        g = core | rim
        # pieces: drop those touching the outside air (surface slivers) or a crack (crack rims) over > 30 % of voxels
        pl, n = ndi.label(g, st)
        if n:
            bg = ndi.binary_dilation(L == 0, ndi.generate_binary_structure(3, 1))
            cr = ndi.binary_dilation(L == 5, ndi.generate_binary_structure(3, 1))
            tot = np.bincount(pl.ravel(), minlength=n + 1)
            fb = np.bincount(pl.ravel(), weights=bg.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            fc = np.bincount(pl.ravel(), weights=cr.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            ok = (fb <= 0.3) & (fc <= 0.3)
            ok[0] = False
            g = ok[pl]
        gal[:, :, a:b] = g[:, :, a - lo:a - lo + (b - a)]
    out[gal] = 6
    # the seam between attached bark and the wood (Background sandwiched between them), as on DUB_16/17/18/22/40
    sm = np.zeros(lab.shape, bool)
    for a in range(0, nz, 200):
        b = min(a + 200, nz)
        lo, hi = max(a - 6, 0), min(b + 6, nz)
        m = seam.mask(out[:, :, lo:hi], SP, 2)
        if m.any():
            lb, k = ndi.label(m | (out[:, :, lo:hi] == 6), st)
            vol = np.bincount(lb.ravel(), minlength=k + 1) * float(np.prod(SP))
            small = vol < seam.SEAM_MIN_MM3
            small[0] = False
            m &= ~small[lb]
        sm[:, :, a:b] = m[:, :, a - lo:a - lo + (b - a)]
    out[sm & (out == 0)] = 6
    return out


if __name__ == "__main__":
    ct = np.load(R / "npy" / f"{CASE}_ct.npy", mmap_mode="r")
    lab0 = np.load(R / "npy" / f"{CASE}_lab.npy")
    lab1 = step_bark(lab0, ct)
    changes(lab0, lab1, "bark")
    lab2 = step_core(lab1, ct)
    changes(lab1, lab2, "core")
    del lab0
    lab3 = step_insect(lab2, ct)
    changes(lab2, lab3, "insect")
    np.save(R / "npy" / f"{CASE}_r12.npy", lab3)
    print("done")
