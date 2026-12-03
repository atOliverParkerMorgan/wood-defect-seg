"""Fissure networks in decayed heartwood are rot, on the logs named in configs/rulings/rot_zone.json (round 7).

The author on DUB_36 (#125, 2026-11-20): "These small parts that are kinda dark dots are in my opinion rot not crack.
Also the rot around the main large rot in the middle is misclassified as cracks in this log." DUB_36 has two piths from
about slice 450 on; brown cubical rot fills the heartwood by the right one, and around both, the same blocky checks at
an earlier stage (short fissures along and across the grain, wood between them) were labelled crack by the models and
the labels alike. `reconcile.crack_to_rot` makes crack rot only within IN_ROT_MM (2 mm) of rot, and these networks are
up to 60 mm from the labelled rot. The long cracks of the log stay cracks: the thin check that runs from the decay out to
the bark, and the wide star shakes of the last 300 slices.

Per cross-section (the log along *axis*), from the labels alone:
1. Long cracks: the crack voxels that survive an opening with a THICK_MM disc (open gaps, not single-voxel fissures),
   in 8-connected pieces that span more than LONG_MM, or more than STRAIGHT_MIN_MM and are straight (the square root of
   the ratio of the largest to the smallest eigenvalue of their coordinates' covariance above STRAIGHT); with the crack
   voxels within THICK_MM of them. They never change.
2. The decay zone: rot and the other crack voxels, closed with a CLOSE_MM disc (fissures a few millimetres apart become
   one patch), holes under HOLE_MM2 filled, opened with an OPEN_MM disc (a single fissure line, or a long crack, is
   thinner and falls away), pieces of at least MIN_AREA_MM2 that are not long and straight (a doubled crack line),
   widened by GROW_MM; never within BARK_MM of bark (the cracks along the bark/wood boundary are not heart rot).
3. Crack in the zone, except the long cracks, becomes Rot.
On DUB_36 (frames every 40 slices, checked by eye, 2026-11-20) it turned 45k crack voxels in the centre into rot and
1.4k beside the rot pockets in the knots; it left the check to the bark, the doubled check on slice 1130 and the star
shakes of slices 1250-1490 crack.

4. Round 10 (2026-12-02, the author's DUB_36 #140-#144, drawn on the clear air at the edge of the rotten core): air the
   models called Healthy wood, in pockets (8-connected, below the midpoint of air and the air threshold) within
   POCKET_MM of rot in the cross-section, is the cavity of the decay: Rot, with its one-voxel rim below the air
   threshold (partial volume, as for cracks). Not a pocket that touches a long crack (its open gap) or is itself long
   and straight (a check). The background step makes such air Rot only when rot is most of its shell; here the walls
   are decayed tissue the models called wood. On DUB_36 (dry run on the release of 2026-12-01): 10.4 cm3 of air and
   6.3 cm3 of rim, z 450-1100; 0.06 cm3 or less of such air touches rot on any other log (the audit of 2026-12-02), so
   this stays with the ruling. Dark tissue near the rot is not taken (the author chose the Core outline of DUB_36's rot
   in the rot review of 2026-10-13); crack pieces near rot are not either (on z1016 that took the check that runs
   from the cavity into sound wood).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

WOOD, ROT, BARK, CRACK = 1, 3, 4, 5
POCKET_MM = 4.0
CLOSE_MM = 2.0
OPEN_MM = 2.0
HOLE_MM2 = 20.0
MIN_AREA_MM2 = 30.0
GROW_MM = 1.0
THICK_MM = 1.5
LONG_MM = 60.0
STRAIGHT = 3.5
STRAIGHT_MIN_MM = 15.0
BARK_MM = 8.0
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "rot_zone.json"
PARAMS = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, float)}


def ruled(case: str, path: Path = RULINGS) -> bool:
    """Whether *case* has a rot-zone ruling."""
    if not Path(path).exists():
        return False
    return case in json.loads(Path(path).read_text()).get("logs", {})


def _disc(mm: float, sp: Sequence[float]) -> np.ndarray:
    r = [int(np.ceil(mm / s)) for s in sp]
    g = np.mgrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1].astype(float)
    return np.hypot(g[0] * sp[0], g[1] * sp[1]) <= mm


def _shape(m: np.ndarray, sp: Sequence[float]) -> Tuple[float, float]:
    """(elongation, extent in mm) of a 2-D piece cut to its bounding box. The extent is the larger of the bounding box's
    longer side and the piece's span along its principal axis, so a crack lying diagonally reads its length (the
    bounding box alone gave an 80 mm diagonal crack about 57 mm: the review of 2026-11-20)."""
    ext = float(max(m.shape[0] * sp[0], m.shape[1] * sp[1]))
    p = np.argwhere(m) * np.asarray(sp, float)
    if len(p) < 5:
        return 1.0, ext
    ev, vec = np.linalg.eigh(np.cov(p.T))
    span = float(np.ptp((p - p.mean(axis=0)) @ vec[:, -1])) + float(min(sp))
    ev = np.clip(ev, 1e-9, None)
    return float(np.sqrt(ev[-1] / ev[0])), max(ext, span)


def _long_cracks(L: np.ndarray, sp: Sequence[float]) -> np.ndarray:
    crack = L == CRACK
    pad = max(int(np.ceil(THICK_MM / min(sp))) + 1, 1)
    t = ndi.binary_opening(np.pad(crack, pad), _disc(THICK_MM, sp))[pad:-pad, pad:-pad]
    lab, n = ndi.label(t, np.ones((3, 3), bool))
    if not n:
        return np.zeros_like(crack)
    keep = np.zeros(n + 1, bool)
    for k, o in enumerate(ndi.find_objects(lab), start=1):
        if o is None:
            continue
        e, ext = _shape(lab[o] == k, sp)
        keep[k] = ext > LONG_MM or (ext > STRAIGHT_MIN_MM and e > STRAIGHT)
    return ndi.binary_dilation(keep[lab], _disc(THICK_MM, sp)) & crack


def zone(L: np.ndarray, sp: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """(the decay zone, the long cracks) of one cross-section (module doc)."""
    long_ = _long_cracks(L, sp)
    src = (L == ROT) | ((L == CRACK) & ~long_)
    if not src.any():
        return np.zeros_like(src), long_
    area = float(sp[0] * sp[1])
    pad = max(int(np.ceil(CLOSE_MM / min(sp))) + 2, 2)
    c = ndi.binary_closing(np.pad(src, pad), _disc(CLOSE_MM, sp))[pad:-pad, pad:-pad]
    h = ndi.binary_fill_holes(c) & ~c
    hl, hn = ndi.label(h)
    if hn:
        c |= ((np.bincount(hl.ravel()) * area) < HOLE_MM2)[hl] & h
    o = ndi.binary_opening(c, _disc(OPEN_MM, sp))
    lab, n = ndi.label(o)
    if not n:
        return np.zeros_like(src), long_
    ok = np.bincount(lab.ravel()) * area >= MIN_AREA_MM2
    ok[0] = False
    for k, ob in enumerate(ndi.find_objects(lab), start=1):
        if ok[k]:
            e, ext = _shape(lab[ob] == k, sp)
            ok[k] = not (ext > STRAIGHT_MIN_MM and e > STRAIGHT)
    z = ndi.binary_dilation(ok[lab], _disc(GROW_MM, sp))
    if (L == BARK).any():
        z &= ndi.distance_transform_edt(L != BARK, sampling=sp) > BARK_MM
    return z, long_


def air_pockets(L: np.ndarray, C: np.ndarray, sp: Sequence[float], clear: float, thr: float,
                long_: np.ndarray, rot: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Step 4 (module doc) on one cross-section: (the pockets' air, their rim) to become Rot; *rot*: the rot whose
    edge counts (default all of it)."""
    rot = L == ROT if rot is None else rot
    none = np.zeros(L.shape, bool)
    if not rot.any():
        return none, none
    A = (C < clear) & (L == WOOD)
    near = ndi.distance_transform_edt(~rot, sampling=sp) <= POCKET_MM
    if not (A & near).any():
        return none, none
    s8 = np.ones((3, 3), bool)
    lab, n = ndi.label(A, s8)
    keep = np.bincount(lab[near & A], minlength=n + 1) > 0
    if long_.any():
        keep &= ~(np.bincount(lab[ndi.binary_dilation(long_, s8) & A], minlength=n + 1) > 0)
    keep[0] = False
    for k, o in enumerate(ndi.find_objects(lab), start=1):
        if keep[k] and o is not None:
            e, ext = _shape(lab[o] == k, sp)
            keep[k] = not (ext > STRAIGHT_MIN_MM and e > STRAIGHT)
    P = keep[lab]
    rim = ndi.binary_dilation(P, s8) & (C < thr) & (L == WOOD) & ~P
    return P, rim


def apply(labels: np.ndarray, zooms: Sequence[float], axis: int, ct: Optional[np.ndarray] = None,
          thr: Optional[float] = None, air: Optional[float] = None, mark: Optional[np.ndarray] = None
          ) -> Tuple[np.ndarray, Dict[str, int]]:
    """The labels with the crack in each cross-section's decay zone as Rot, and the voxel count; with *ct*, the air
    threshold *thr* and the CT of *air*, also step 4 (the air pockets at the edge of the rot). *mark* is set True, in
    place, on the voxels step 4 made Rot (the pins read them as the wood the author saw: `pins.apply(seen_wood=...)`)."""
    from wood_seg.annotation.bark.pipeline import slice_of

    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    out = np.array(labels, np.uint8, copy=True)
    pockets = ct is not None and thr is not None and air is not None
    clear = (float(air) + float(thr)) / 2.0 if pockets else 0.0
    n = n_air = n_rim = 0
    for z in range(out.shape[axis]):
        L = np.asarray(slice_of(out, axis, z))
        has_crack, has_rot = bool((L == CRACK).any()), bool((L == ROT).any())
        if not has_crack and not (pockets and has_rot):
            continue
        idx = [slice(None)] * 3
        idx[axis] = z
        S = out[tuple(idx)]
        long_ = np.zeros(L.shape, bool)
        if has_crack:
            zn, long_ = zone(L, sp)
            conv = zn & (L == CRACK) & ~long_
            if conv.any():
                S[conv] = ROT
                n += int(conv.sum())
        if pockets:
            P, rim = air_pockets(np.asarray(S), np.asarray(slice_of(ct, axis, z)), sp, clear, float(thr), long_)
            S[P | rim] = ROT
            if mark is not None:
                slice_of(mark, axis, z)[P | rim] = True
            n_air += int(P.sum())
            n_rim += int(rim.sum())
    return out, {"rot_zone_vox": n, "pocket_air_vox": n_air, "pocket_rim_vox": n_rim}


def pockets_after_pins(labels: np.ndarray, zooms: Sequence[float], axis: int, ct: np.ndarray, thr: float, air: float,
                       pinned: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Round 10 (2026-12-02), after the author's pins and Claude's edits, on a ruled log: step 4 once more, for the rot
    the pins painted. The pins run after step 4, so the air beside rot they drew was out of its reach (DUB_36: the
    pockets beside the ring shake that #142 made Rot, z596-622, 0.8-2 mm from it). The same tests (POCKET_MM, a long
    crack's gap, a long straight check, the rim); the rot that counts is the pins' only (the models' rot had step 4);
    a voxel a pin set (*pinned*) never changes."""
    from wood_seg.annotation.bark.pipeline import slice_of

    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    out = np.array(labels, np.uint8, copy=True)
    clear = (float(air) + float(thr)) / 2.0
    n_air = n_rim = 0
    for z in range(out.shape[axis]):
        L = np.asarray(slice_of(out, axis, z))
        keep = np.asarray(slice_of(pinned, axis, z))
        pin_rot = keep & (L == ROT)
        if not pin_rot.any():
            continue
        long_ = _long_cracks(L, sp) if (L == CRACK).any() else np.zeros(L.shape, bool)
        P, rim = air_pockets(L, np.asarray(slice_of(ct, axis, z)), sp, clear, float(thr), long_, rot=pin_rot)
        P &= ~keep
        rim &= ~keep
        idx = [slice(None)] * 3
        idx[axis] = z
        out[tuple(idx)][P | rim] = ROT
        n_air += int(P.sum())
        n_rim += int(rim.sum())
    return out, {"pocket_air_vox": n_air, "pocket_rim_vox": n_rim}
