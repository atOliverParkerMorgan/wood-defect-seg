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
   into sound wood is crack). Round 5 (2026-11-14, DUB_36 #81 #91 #97 #98 #115): a crack voxel within IN_ROT_MM of rot
   is in the rot and Rot, whatever the piece's size; a piece with at least IN_ROT_SHARE of its voxels there is Rot up
   to LEAVE_MM from the rot, and runs on as Crack beyond ("in_rot"). A crack piece (26-connected) becomes Rot when at least NEAR_SHARE of it lies within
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
   voxels at least half air plus one voxel. Only a sheet (thin along one direction, ROT_SHEET_SD_MM) is a crack's seam;
   a compact rotten core touching a crack stays rot (the user's pin on DUB_13, 2026-10-26: "This is rot").

The user's pins of 2026-10-26 added (review 2, round 2):

4. Specks: a crack piece under SPECK_MM3 that is not a sheet is a hole, not a crack: Rot inside a decayed knot (its
   shell mostly knot and rot: DUB_23's hollow knot), else Insect (round holes, DUB_14 and DUB_17: "seems like insect
   damage ... not exactly a crack").
5. Galleries: insect damage takes the dark wood voxels connected to it (never bark: dark bark is as dark) (darkness at least GROW_DARK, the redraw's half-air
   point minus a margin; earlywood rings are about 0.25) up to GROW_MM in the cross-section (DUB_18/36/40: galleries
   only partly labelled).
6. Rotten knots: rot takes the knot and wood voxels darker than sound wood (darkness at least ROT_DARK) connected to
   it inside the knot, up to ROT_GROW_MM; never outside knots, where the dried band under the bark is as dark
   (DUB_20, DUB_9: "this is rot", "missing a bit of rot").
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
IN_ROT_MM = 2.0                 # round 5: a crack voxel this close to rot is in the rot
IN_ROT_SHARE = 0.6
LEAVE_MM = 5.0
ROT_SHEET_SD_MM = 1.5
SPECK_MM3 = 30.0
AFTER_CRACK_SPECK_MM3 = 5.0     # round 9: after the pins, a crack piece this small touching insect is insect
TISSUE_SPECK_MM3 = {KNOT: 5.0, ROT: 5.0, INSECT: 2.0}    # step 7 (round 6 audit): pieces smaller than this
GROW_DARK = 0.4
GROW_MM = 2.5
ROT_DARK = 0.2
ROT_GROW_MM = 4.0
PARAMS = {"rot_sheet_sd_mm": ROT_SHEET_SD_MM, "speck_mm3": SPECK_MM3, "grow_dark": GROW_DARK, "grow_mm": GROW_MM,
          "rot_dark": ROT_DARK, "rot_grow_mm": ROT_GROW_MM, "unify_along_mm": UNIFY_ALONG_MM, "near_rot_mm": NEAR_ROT_MM, "near_share": NEAR_SHARE,
          "cavity_mm": CAVITY_MM, "context_mm": CONTEXT_MM, "context_share": CONTEXT_SHARE, "touch_share": TOUCH_SHARE,
          "thin_mm": THIN_MM, "air_max": AIR_MAX, "porous_max": POROUS_MAX}


def unify_insect_crack(labels: np.ndarray, zooms: Sequence[float], axis: int, spare_insect: Optional[np.ndarray] = None,
                       spare_crack: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 1: every object of touching insect and crack voxels becomes one class by its length along the log.
    *spare_insect* / *spare_crack*: voxels the author's own component decisions made Insect / Crack (keeps and
    relabels); they keep their class (round 6 audit: 153 insect keeps had become Crack, 18 crack relabels Insect)."""
    out = np.array(labels, np.uint8, copy=True)
    both = (out == INSECT) | (out == CRACK)
    stats = {"objects": 0, "to_crack_vox": 0, "to_insect_vox": 0, "spared_vox": 0}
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
    sp = 0
    if spare_insect is not None:
        sp += int((go_c & spare_insect).sum())
        go_c &= ~np.asarray(spare_insect, bool)
    if spare_crack is not None:
        sp += int((go_i & spare_crack).sum())
        go_i &= ~np.asarray(spare_crack, bool)
    stats["spared_vox"] = sp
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


def _sheet(m: np.ndarray, zooms: Sequence[float]) -> bool:
    """Whether a piece is a sheet: thinnest spread at most ROT_SHEET_SD_MM and at most a third of the middle one."""
    pts = np.argwhere(m).astype(np.float64)
    if len(pts) < 4:
        return False
    if len(pts) > 50_000:
        pts = pts[:: len(pts) // 50_000 + 1]
    pts *= np.asarray(zooms, np.float64)
    sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((pts - pts.mean(axis=0)).T)), 0.0))
    return bool(sd[0] <= ROT_SHEET_SD_MM and sd[0] * 3 <= sd[1])


def specks(labels: np.ndarray, zooms: Sequence[float]) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 4 (module doc)."""
    out = np.array(labels, np.uint8, copy=True)
    stats = {"to_rot": 0, "to_insect": 0}
    cl, n = ndi.label(out == CRACK, S26)
    if not n:
        return out, stats
    vox = float(np.prod(zooms))
    sizes = np.bincount(cl.ravel())
    for i, o in enumerate(ndi.find_objects(cl), start=1):
        if o is None or sizes[i] * vox > SPECK_MM3:
            continue
        oo = _box(o, 1.0, zooms, out.shape)
        m = cl[oo] == i
        if _sheet(m, zooms):
            continue
        L = out[oo]
        sh = ndi.binary_dilation(m, S26) & ~m
        tissue = np.isin(L[sh], (WOOD, KNOT, ROT, BARK))
        decayed = float(np.isin(L[sh], (KNOT, ROT)).sum()) / max(int(tissue.sum()), 1) >= CONTEXT_SHARE \
            and (L[sh] == ROT).any()
        L[m] = ROT if decayed else INSECT
        stats["to_rot" if decayed else "to_insect"] += int(m.sum())
    return out, stats


def _grow(out: np.ndarray, seed_cls: int, into: np.ndarray, mm: float, zooms: Sequence[float], axis: int,
          quiet: Optional[np.ndarray] = None) -> int:
    """Grow *seed_cls* (but not its *quiet* voxels) into the voxels of *into* connected to it, up to *mm* in the
    cross-section; the count."""
    inplane = np.ones((3, 3, 3), bool)
    for sl in (slice(0, 1), slice(2, 3)):
        idx = [slice(None)] * 3
        idx[axis] = sl
        inplane[tuple(idx)] = False
    step = float(min(z for k, z in enumerate(zooms) if k != axis))
    grown = out == seed_cls
    if quiet is not None:
        grown &= ~quiet
    total = 0
    for _ in range(max(int(round(mm / step)), 1)):
        new = ndi.binary_dilation(grown, inplane) & into & ~grown
        if not new.any():
            break
        grown |= new
        total += int(new.sum())
    out[grown & into] = seed_cls
    return total


def grow(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int, air: float, wood: float,
         quiet: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """Steps 5 and 6 (module doc). *quiet*: insect voxels that do not grow (round 5: the pockets of `voids` step 4,
    air in the wood whose surroundings are not a gallery's dark walls; on DUB_4 they had grown into 4x their volume of
    the dried band)."""
    out = np.array(labels, np.uint8, copy=True)
    den = max(wood - air, 1.0)
    dark = (wood - np.asarray(ct, np.float32)) / den
    stats = {"insect": 0, "rot": 0}
    if (out == INSECT).any():
        stats["insect"] = _grow(out, INSECT, (out == WOOD) & (dark >= GROW_DARK), GROW_MM, zooms, axis, quiet)
    if (out == ROT).any() and (out == KNOT).any():
        # inside knots: the knot voxels, and wood enclosed by the knot (its closing in the cross-section)
        shape = [5, 5, 5]
        shape[axis] = 1
        knot_zone = ndi.binary_closing(out == KNOT, structure=np.ones(shape, bool))
        into = (np.isin(out, (KNOT,)) | (knot_zone & (out == WOOD))) & (dark >= ROT_DARK)
        stats["rot"] = _grow(out, ROT, into, ROT_GROW_MM, zooms, axis)
    return out, stats


def _within(mask: np.ndarray, mm: float, zooms: Sequence[float], chunk: int = 128) -> np.ndarray:
    """Voxels at most *mm* from *mask* (the distance transform thresholded), computed in chunks along the box's longest
    side padded by *mm*: exact up to *mm*, without a float64 transform of a whole log (a ring shake's box)."""
    ax = int(np.argmax(mask.shape))
    pad = int(np.ceil(mm / float(zooms[ax]))) + 1
    out = np.zeros(mask.shape, bool)
    n = mask.shape[ax]
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        lo, hi = max(a - pad, 0), min(b + pad, n)
        sl = [slice(None)] * 3
        sl[ax] = slice(lo, hi)
        sub = mask[tuple(sl)]
        if not sub.any():
            continue
        near = ndi.distance_transform_edt(~sub, sampling=zooms) <= mm
        keep = [slice(None)] * 3
        keep[ax] = slice(a - lo, a - lo + (b - a))
        dst = [slice(None)] * 3
        dst[ax] = slice(a, b)
        out[tuple(dst)] = near[tuple(keep)]
    return out


def crack_to_rot(labels: np.ndarray, zooms: Sequence[float]) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 2 (module doc)."""
    out = np.array(labels, np.uint8, copy=True)
    src = np.asarray(labels)                       # rot and knot as given: what one piece became does not judge the next
    stats = {"near_rot": 0, "decayed_knot_cavity": 0, "in_rot": 0}
    cl, n = ndi.label(out == CRACK, S26)
    if not n or not (out == ROT).any():
        return out, stats
    sizes = np.bincount(cl.ravel())
    near_b, c_in, c_out = _ball(NEAR_ROT_MM, zooms), _ball(CONTEXT_MM[0], zooms), _ball(CONTEXT_MM[1], zooms)
    for i, o in enumerate(ndi.find_objects(cl), start=1):
        if o is None:
            continue
        oo = _box(o, max(NEAR_ROT_MM, CONTEXT_MM[1], LEAVE_MM), zooms, out.shape)
        m = cl[oo] == i
        L = out[oo]
        rot = src[oo] == ROT
        if not rot.any():
            continue
        # round 5 (DUB_36 #81 #91 #97 #98 #115: "the cracks labelled here are rot"): a crack voxel within IN_ROT_MM of
        # rot is in the rot; a piece that lies mostly there is rot up to LEAVE_MM out, and runs on as crack beyond
        inr = m & _within(rot, IN_ROT_MM, zooms)
        if inr.sum() >= IN_ROT_SHARE * m.sum():
            inr = m & _within(rot, LEAVE_MM, zooms)
        kind, close = (None, np.zeros_like(m)) if sizes[i] < MIN_VOX else \
            _crack_kind(m, np.asarray(src[oo]), rot, near_b, c_in, c_out, zooms)
        if kind:
            L[close] = ROT
            stats[kind] += int(close.sum())
        extra = inr & ~close
        L[extra] = ROT
        stats["in_rot"] += int(extra.sum())
    return out, stats


def _crack_kind(m: np.ndarray, L: np.ndarray, rot: np.ndarray, near_b: np.ndarray, c_in: np.ndarray,
                c_out: np.ndarray, zooms: Sequence[float]):
    """Step 2's rules of 2026-10-25 for one crack piece *m* in its box of labels *L*: (kind or None, voxels to Rot)."""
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
    return kind, (close if kind else np.zeros_like(m))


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
        if float((C[m] < half).mean()) > AIR_MAX or _thick_mm(m, zooms) > THIN_MM or not _sheet(m, zooms):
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


def tissue_specks(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], thr: float
                  ) -> Tuple[np.ndarray, Dict[str, int]]:
    """Step 7 (round 6 audit, 2026-11-18): a 26-connected piece of Knot, Rot or Insect smaller than TISSUE_SPECK_MM3
    takes the tissue most common around each of its voxels (Healthy wood, Knot, Rot or Bark; `voids.majority_tissue`).
    Over the logs of 2026-11-14 there were 6,436 knot pieces under 5 mm3 (88 % of DUB_2's: fragments of the removed
    stripe), 431 of rot and 3,447 of insect (the grow's scatter around galleries); a knot or a rot is never that small.
    Insect voxels of clear air (CT at most *thr*) stay: a pinhole. Voxel counts per class."""
    from wood_seg.annotation.voids import majority_tissue

    out = np.array(labels, np.uint8, copy=True)
    vox = float(np.prod(zooms))
    stats = {"knot": 0, "rot": 0, "insect": 0}
    for cls, name in ((KNOT, "knot"), (ROT, "rot"), (INSECT, "insect")):
        lab, n = ndi.label(out == cls, S26)
        if not n:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1) * vox
        small = sizes < TISSUE_SPECK_MM3[cls]
        small[0] = False
        m = small[lab]
        if cls == INSECT:
            m &= np.asarray(ct, np.float32) > thr
        idx = np.nonzero(m)
        if not idx[0].size:
            continue
        out[idx] = majority_tissue(out, idx)
        stats[name] = int(idx[0].size)
    return out, stats


CUT_ALONG_MM = 8.0          # round 11: a crack piece at most this long along the log is a gallery cut across
CUT_CONT_MM = (3.0, 12.0)   # unless other crack continues it this far beyond its ends
CUT_CONT_INPLANE_MM = 1.5   # within this in the cross-section
CUT_END_MM = 15.0           # nor within this of the log's ends (end checks)


CUT_NEAR_MM = 3.0           # a piece this close to Knot or Rot is left to the knot and rot rules
CUT_OPEN_VOX = 2            # a piece with this many voxels at or below the air threshold is open (a gallery)


def galleries_cut_across(labels: np.ndarray, zooms: Sequence[float], axis: int = 2,
                         keep: Optional[np.ndarray] = None, spare: Optional[np.ndarray] = None,
                         ct: Optional[np.ndarray] = None, thr: Optional[float] = None
                         ) -> Tuple[np.ndarray, Dict[str, int]]:
    """Round 11 (2026-12-13), after the pins: crack pieces confined to a few millimetres along the log are insect
    galleries. A check or shake runs along the grain for centimetres (its sheet holds the log's axis); the pinhole
    borers of the stored logs cut tunnels 1-2 mm wide along a growth ring or radially inwards, each in one
    cross-section, and the models and the crack redraw called many of them Crack (DUB_14/17/18/22/40: dots of Crack in
    the planes along the log beside identical dots of Insect). The README's convention already calls a network confined
    to one cross-section Insect; the redraw's transverse rule took only networks >= 15 mm across, the speck rule only
    pieces that are not sheets.

    A 26-connected Crack piece becomes Insect when it spans at most CUT_ALONG_MM along the log, no other crack lies within
    CUT_CONT_INPLANE_MM of it in the cross-section over CUT_CONT_MM beyond either end (a crack the redraw cut into pieces
    runs on), it touches no Bark, Background or label 7 (the seam under the bark, crack mouths and the gap under lifting
    bark are other conventions), it lies at least CUT_NEAR_MM from Knot and Rot (a dark seam along a knot is rot, a
    crack through a sound knot is crack, specks in a hollow knot are its rot: DUB_27 z585, DUB_35 z542, DUB_23 z1128
    with the author's pin p23), it lies at least CUT_END_MM from the log's ends (end checks), and it holds no voxel a
    pin set (*keep*) nor one of the author's crack decisions (*spare*: `apply.written_as(..., 5)`). With the CT (*ct*,
    *thr* the log's air threshold) only an open piece (at least CUT_OPEN_VOX voxels at or below *thr*) is a gallery;
    a short isolated piece with no air is neither a gap nor a tunnel but the dark earlywood of a ring the redraw
    followed (DUB_40 z1281: dashed arcs along two rings, rings intact on the CT) and becomes Healthy wood, unless it
    touches Insect (the dim end of a gallery, DUB_40 z736), when it is Insect too. Voxel and
    piece counts: "pieces"/"voxels" made Insect, "ring_pieces"/"ring_voxels" made Healthy wood."""
    out = np.array(labels, np.uint8, copy=True)
    stats = {"pieces": 0, "voxels": 0, "ring_pieces": 0, "ring_voxels": 0}
    crack = out == CRACK
    if not crack.any():
        return out, stats
    try:
        lab, n = ndi.label(crack, S26, output=np.uint16)
    except RuntimeError:
        lab, n = ndi.label(crack, S26)
    inpl = [a for a in range(3) if a != axis]
    vz = np.moveaxis(out, axis, -1)          # a view: slices along the log without copies of the volume
    log_z = np.flatnonzero([bool(((vz[..., k] != 0) & (vz[..., k] != 7)).any()) for k in range(vz.shape[-1])])
    if not log_z.size:
        return out, stats
    end = int(round(CUT_END_MM / zooms[axis]))
    zlo, zhi = int(log_z[0]) + end, int(log_z[-1]) - end
    along = int(np.floor(CUT_ALONG_MM / zooms[axis]))
    c0, c1 = (int(round(v / zooms[axis])) for v in CUT_CONT_MM)
    r = max(int(np.ceil(CUT_CONT_INPLANE_MM / zooms[inpl[0]])), 1)
    near = max(int(np.ceil(CUT_NEAR_MM / zooms[inpl[0]])), 1)
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        if o is None:
            continue
        za, zb = o[axis].start, o[axis].stop
        if zb - za > along or za < zlo or zb - 1 > zhi:
            continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o)
        m = lab[g] == i
        og = out[g]
        shell = ndi.binary_dilation(m, S26) & ~m
        if (shell & ((og == 0) | (og == BARK) | (og == 7))).any():
            continue
        g2 = tuple(slice(max(s.start - near, 0), s.stop + near) for s in o)
        o2 = out[g2]
        kr = (o2 == KNOT) | (o2 == ROT)
        if kr.any():
            m2 = lab[g2] == i
            if (ndi.binary_dilation(m2, S26, iterations=near) & kr).any():
                continue
        if keep is not None and (m & keep[g]).any():
            continue
        if spare is not None and (m & spare[g]).any():
            continue
        foot = np.moveaxis(m, axis, -1).any(axis=-1)
        foot = ndi.binary_dilation(np.pad(foot, r), iterations=r)
        sl = [None, None, None]
        for k, a in enumerate(inpl):
            sl[a] = slice(g[a].start - r, g[a].stop + r)
        cont = False
        for a0, a1 in ((za - c1, za - c0), (zb - 1 + c0, zb - 1 + c1 + 1)):
            a0, a1 = max(a0, 0), min(a1, out.shape[axis])
            if a1 <= a0:
                continue
            idx = list(sl)
            pad = [(0, 0), (0, 0)]
            for k, a in enumerate(inpl):
                lo, hi = idx[a].start, idx[a].stop
                pad[k] = (max(-lo, 0), max(hi - out.shape[a], 0))
                idx[a] = slice(max(lo, 0), min(hi, out.shape[a]))
            idx[axis] = slice(a0, a1)
            blk = np.moveaxis(crack[tuple(idx)], axis, -1)
            f = foot[pad[0][0]:foot.shape[0] - pad[0][1], pad[1][0]:foot.shape[1] - pad[1][1]]
            if (blk & f[:, :, None]).any():
                cont = True
                break
        if cont:
            continue
        sub = out[g]
        if (ct is not None and thr is not None and int((np.asarray(ct[g])[m] <= thr).sum()) < CUT_OPEN_VOX
                and not (shell & (og == INSECT)).any()):
            sub[m] = WOOD
            stats["ring_pieces"] += 1
            stats["ring_voxels"] += int(m.sum())
            continue
        sub[m] = INSECT
        stats["pieces"] += 1
        stats["voxels"] += int(m.sum())
    return out, stats


def after_pins(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], thr: float,
               keep: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """Round 9 (2026-12-01), after the author's pins: the pins act within their reach along the log, so an insect pin
    on part of a crack piece left the rest Crack, touching the new Insect (DUB_14: 133 crack pieces under 5 mm3, every
    sampled one beside insect, at the slices of its 53 insect pins), and wood areas over knots left knot fragments
    (DUB_2: 64 under 5 mm3). Insect and crack never touch (README), and a knot or rot is never that small (step 7):
    a crack piece under AFTER_CRACK_SPECK_MM3 that touches Insect becomes Insect, then step 7 (`tissue_specks`) once
    more. Voxels the pins set (*keep*) never change. Voxel counts."""
    out = np.array(labels, np.uint8, copy=True)
    vox = float(np.prod(zooms))
    stats = {"crack_to_insect": 0}
    lab, n = ndi.label(out == CRACK, S26)
    if n:
        sizes = np.bincount(lab.ravel(), minlength=n + 1) * vox
        small = sizes < AFTER_CRACK_SPECK_MM3
        small[0] = False
        cand = small[lab]
        if cand.any():
            near = ndi.binary_dilation(out == INSECT, S26) & cand
            ids = np.unique(lab[near])
            m = np.isin(lab, ids[ids > 0])
            if keep is not None:
                m &= ~keep
            out[m] = INSECT
            stats["crack_to_insect"] = int(m.sum())
    del lab
    res, st = tissue_specks(out, ct, zooms, thr)
    if keep is not None:
        res[keep] = out[keep]
    stats.update({f"specks_{k}": v for k, v in st.items()})
    return res, stats


def apply(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int, air: float, wood: float,
          gap: Optional[np.ndarray] = None, quiet: Optional[np.ndarray] = None,
          spare_insect: Optional[np.ndarray] = None, spare_crack: Optional[np.ndarray] = None
          ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Steps 1-7 in order (module doc; 7: `tissue_specks`); *quiet*: insect voxels that do not grow (`grow`); *spare_insect*,
    *spare_crack*: the author's decisions, kept by step 1 (`unify_insect_crack`)."""
    zooms = tuple(float(z) for z in zooms)
    out, s1 = unify_insect_crack(labels, zooms, axis, spare_insect, spare_crack)
    out, s2 = crack_to_rot(out, zooms)
    out, s3 = rot_to_crack(out, ct, zooms, axis, air, wood, gap)
    out, s4 = specks(out, zooms)
    out, s5 = grow(out, ct, zooms, axis, air, wood, quiet)
    out, s7 = tissue_specks(out, ct, zooms, (air + wood) / 2.0)
    return out, {"insect_crack": s1, "crack_to_rot": s2, "rot_to_crack": s3, "specks": s4, "grow": s5,
                 "tissue_specks": s7}
