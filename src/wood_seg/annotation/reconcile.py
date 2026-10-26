"""Defects that touch decided as one object: the last step of the background step (review 2, 2026-10-25).

The user's review of the 2026-10-19 release found crack and insect damage touching (DUB_14), rot taken for crack
(DUB_9, DUB_15) and crack for rot (DUB_10, DUB_13), and cracks along the edge of rot (DUB_8). Steps, on the final labels
after the void step:

1. Insect damage and crack never touch (the user, 2026-10-25). A 26-connected object of insect and crack voxels that
   holds both is one object: Crack when it runs at least UNIFY_ALONG_MM along the log (a check or shake: cracks run on
   for centimetres), else Insect (a gallery network, confined to a few millimetres along the log, whose tips the crack
   redraw called crack). Of the 804 insect components touching a crack on the 31 logs, many kept ones were Y-shaped
   galleries 1-5 mm along the log with red tips; others ring shakes split into crack and insect pieces.
2. Crack -> Rot: air in decayed tissue is rot (the user's Q3: air enclosed in rot is rot; only a crack that continues
   into sound wood is crack). A crack piece (26-connected) becomes Rot when at least NEAR_SHARE of it lies within
   NEAR_ROT_MM of rot (a crack along the edge of rot or inside it: DUB_8, DUB_21, DUB_27, DUB_34), or when it is a cavity
   at least CAVITY_MM thick whose surroundings (a shell CONTEXT_MM out) are mostly knot and rot (a hollow, decayed knot:
   DUB_15, DUB_28). Only the piece's voxels within NEAR_ROT_MM of the rot (or of the decayed knot) change: where the
   crack runs on into sound wood, that part stays crack (DUB_36: a thin crack leaving a cavity). On crops of 24 crack
   pieces bordering rot on 12 logs (2026-10-26) all were air in decayed knots or along rot; a crack through a knot that
   runs on into the wood has wood around most of it and stays.
3. Rot -> Crack: a crack through a sound knot is crack (DUB_10, DUB_13: the stage-2 teacher called the part inside the
   knot rot). A rot piece that touches crack (at least TOUCH_SHARE of its shell), is at most THIN_MM thick, mostly tissue
   (at most AIR_MAX air: the voids of cubical rot on DUB_28/36 are rot) and not porous (POROUS_MAX, the share of
   partial-density voxels in its 1.5 mm closing; DUB_8's decayed sliver is 0.52, cracks through knots 0.1-0.47): its crack
   gap becomes Crack and the rest the knot or wood around it. The gap is the redrawn crack where given (*gap*), else the
   voxels at least half air plus one voxel.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

WOOD, KNOT, ROT, BARK, CRACK, INSECT = 1, 2, 3, 4, 5, 6
S26 = np.ones((3, 3, 3), bool)
UNIFY_ALONG_MM = 15.0
NEAR_ROT_MM = 3.0
NEAR_SHARE = 0.6
CAVITY_MM = 4.0
CONTEXT_MM = (1.5, 3.0)
CONTEXT_SHARE = 0.5
TOUCH_SHARE = 0.1
THIN_MM = 8.0
AIR_MAX = 0.35
POROUS_MAX = 0.5
MIN_VOX = 20
PARAMS = {"unify_along_mm": UNIFY_ALONG_MM, "near_rot_mm": NEAR_ROT_MM, "near_share": NEAR_SHARE,
          "cavity_mm": CAVITY_MM, "context_mm": CONTEXT_MM, "context_share": CONTEXT_SHARE, "touch_share": TOUCH_SHARE,
          "thin_mm": THIN_MM, "air_max": AIR_MAX, "porous_max": POROUS_MAX}


def unify_insect_crack(labels: np.ndarray, zooms: Sequence[float], axis: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 1: every object of touching insect and crack voxels becomes one class by its length along the log."""
    out = np.array(labels, np.uint8, copy=True)
    both = (out == INSECT) | (out == CRACK)
    stats = {"objects": 0, "to_crack_vox": 0, "to_insect_vox": 0}
    if not both.any():
        return out, stats
    lab, n = ndi.label(both, S26)
    if not n:
        return out, stats
    ins = np.bincount(lab[out == INSECT], minlength=n + 1)
    cra = np.bincount(lab[out == CRACK], minlength=n + 1)
    mixed = np.flatnonzero((ins > 0) & (cra > 0))
    mixed = mixed[mixed > 0]
    if not mixed.size:
        return out, stats
    objs = ndi.find_objects(lab)
    to = np.zeros(n + 1, np.uint8)
    for i in mixed:
        s = objs[i - 1][axis]
        to[i] = CRACK if (s.stop - s.start) * float(zooms[axis]) >= UNIFY_ALONG_MM else INSECT
    t = to[lab]
    go_c = (t == CRACK) & (out == INSECT)
    go_i = (t == INSECT) & (out == CRACK)
    out[go_c] = CRACK
    out[go_i] = INSECT
    stats.update(objects=int(mixed.size), to_crack_vox=int(go_c.sum()), to_insect_vox=int(go_i.sum()))
    return out, stats


def _ball(r_mm: float, zooms: Sequence[float]) -> np.ndarray:
    k = [max(int(round(r_mm / z)), 1) for z in zooms]
    g = np.ogrid[tuple(slice(-q, q + 1) for q in k)]
    return sum((gi * z / r_mm) ** 2 for gi, z in zip(g, zooms)) <= 1.0


def _box(o: Tuple[slice, ...], pad_mm: float, zooms: Sequence[float], shape) -> Tuple[slice, ...]:
    return tuple(slice(max(s.start - int(np.ceil(pad_mm / z)) - 1, 0), min(s.stop + int(np.ceil(pad_mm / z)) + 1, d))
                 for s, z, d in zip(o, zooms, shape))


def _thick_mm(m: np.ndarray, zooms: Sequence[float]) -> float:
    return 2.0 * float(ndi.distance_transform_edt(np.pad(m, 1), sampling=zooms).max())


def crack_to_rot(labels: np.ndarray, zooms: Sequence[float]) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 2 (module doc)."""
    out = np.array(labels, np.uint8, copy=True)
    stats = {"near_rot": 0, "decayed_knot_cavity": 0}
    cl, n = ndi.label(out == CRACK, S26)
    if not n or not (out == ROT).any():
        return out, stats
    sizes = np.bincount(cl.ravel())
    near_b, c_in, c_out = _ball(NEAR_ROT_MM, zooms), _ball(CONTEXT_MM[0], zooms), _ball(CONTEXT_MM[1], zooms)
    for i, o in enumerate(ndi.find_objects(cl), start=1):
        if o is None or sizes[i] < MIN_VOX:
            continue
        oo = _box(o, max(NEAR_ROT_MM, CONTEXT_MM[1]), zooms, out.shape)
        m = cl[oo] == i
        L = out[oo]
        rot = L == ROT
        if not rot.any():
            continue
        kind = None
        # a cavity in a decayed knot first (the user's Q4: a hollow knot centre is rot): all of it near knot or rot,
        # not only the rim along the rot (DUB_23: a ring of crack had stayed inside a hollow knot)
        ring = ndi.binary_dilation(m, c_out) & ~ndi.binary_dilation(m, c_in)
        ctx = L[ring]
        tissue = np.isin(ctx, (WOOD, KNOT, ROT))
        share = float(np.isin(ctx, (KNOT, ROT)).sum()) / max(int(tissue.sum()), 1)
        if share >= CONTEXT_SHARE and _thick_mm(m, zooms) >= CAVITY_MM:
            kind = "decayed_knot_cavity"
            # its thick body (what survives an opening with a 1.5 mm ball) and everything near knot or rot; a thin
            # sheet that runs off into the wood is a crack leaving the cavity and stays (DUB_36)
            body = ndi.binary_dilation(ndi.binary_opening(np.pad(m, 3), c_in)[3:-3, 3:-3, 3:-3], S26) & m
            close = body | (ndi.binary_dilation(np.isin(L, (KNOT, ROT)), near_b) & m)
        else:
            close = ndi.binary_dilation(rot, near_b) & m
            if float(close.sum()) / float(m.sum()) >= NEAR_SHARE:
                kind = "near_rot"
        if kind:
            L[close] = ROT
            stats[kind] += int(close.sum())
    return out, stats


def rot_to_crack(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int, air: float, wood: float,
                 gap: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 3 (module doc). *air*, *wood*: CT of air and of sound wood, for the half-air test and the porosity."""
    out = np.array(labels, np.uint8, copy=True)
    stats = {"pieces": 0, "to_crack": 0, "to_tissue": 0}
    rl, n = ndi.label(out == ROT, S26)
    if not n or not (out == CRACK).any():
        return out, stats
    sizes = np.bincount(rl.ravel())
    den = max(wood - air, 1.0)
    half = air + 0.5 * den
    b15 = _ball(1.5, zooms)
    inplane = np.ones((3, 3, 3), bool)
    inplane[tuple(slice(0, 1) if k == axis else slice(None) for k in range(3))] = False
    inplane[tuple(slice(2, 3) if k == axis else slice(None) for k in range(3))] = False
    for i, o in enumerate(ndi.find_objects(rl), start=1):
        if o is None or sizes[i] < MIN_VOX:
            continue
        oo = _box(o, 2.0, zooms, out.shape)
        m = rl[oo] == i
        L = out[oo]
        sh = ndi.binary_dilation(m, S26) & ~m
        tot = int(sh.sum())
        if not tot or float((L[sh] == CRACK).sum()) / tot < TOUCH_SHARE:
            continue
        C = np.asarray(ct[oo], np.float32)
        if float((C[m] < half).mean()) > AIR_MAX or _thick_mm(m, zooms) > THIN_MM:
            continue
        closed = ndi.binary_closing(np.pad(m, 3), b15)[3:-3, 3:-3, 3:-3] | m
        cc = C[closed]
        if float(((cc > air + 0.15 * den) & (cc < air + 0.75 * den)).mean()) > POROUS_MAX:
            continue
        g = (np.asarray(gap[oo], bool) if gap is not None else ndi.binary_dilation(C < half, inplane)) & m
        rest = m & ~g
        knot_n, wood_n = int((L[sh] == KNOT).sum()), int((L[sh] == WOOD).sum())
        L[g] = CRACK
        L[rest] = KNOT if knot_n >= wood_n else WOOD
        stats["pieces"] += 1
        stats["to_crack"] += int(g.sum())
        stats["to_tissue"] += int(rest.sum())
    return out, stats


def apply(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int, air: float, wood: float,
          gap: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """Steps 1-3 in order: insect/crack objects, crack in decayed tissue, crack through sound knots."""
    zooms = tuple(float(z) for z in zooms)
    out, s1 = unify_insect_crack(labels, zooms, axis)
    out, s2 = crack_to_rot(out, zooms)
    out, s3 = rot_to_crack(out, ct, zooms, axis, air, wood, gap)
    return out, {"insect_crack": s1, "crack_to_rot": s2, "rot_to_crack": s3}
