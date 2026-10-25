"""Rules on the redrawn crack core, and the codes that write it into a labelmap.

- the pith is a dark tube along the log, not a crack (the user's deletes, 2026-10-11);
- a thin network confined to one cross-section is an insect gallery (ambrosia beetles), not a crack; a piece of a
  crack that runs on along the log is not (the review of 2026-10-19: radial checks the redraw had cut into thin
  pieces became insect slabs, 28,485 voxels on gold dub_37_part4 and the end checks of DUB_18);
- the air sheet under lifting bark is background; the mouth of a radial check through the bark is crack.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import air_level
from wood_seg.annotation.crack.redraw import STRUCT26, Params, envelope_and_material, finish, redraw

CODE_NONE, CODE_CRACK, CODE_INSECT, CODE_BACKGROUND, CODE_WOOD = 0, 1, 2, 3, 4
LABEL_WOOD, LABEL_ROT, LABEL_CRACK, LABEL_INSECT = 1, 3, 5, 6

TRANSVERSE_ALONG_MM = 5.0
TRANSVERSE_ACROSS_MM = 15.0
TRANSVERSE_COS = math.cos(math.radians(20))
PITH_ACROSS_MM = 6.0
PITH_R_FRAC = 0.15
PITH_ALONG_MM = 20.0
SHEET_DEPTH_MM = 25.0
BARK_NEAR_MM = 4.0
SHEET_COS = math.cos(math.radians(30))
LONG_INSECT_ALONG_MM = 15.0
LONG_INSECT_COS = 0.5
CONTINUE_SLICES = 3
CONTINUE_FRAC = 0.5


def _components(mask: np.ndarray):
    lab, k = ndi.label(mask, STRUCT26)
    return lab, k, ndi.find_objects(lab)


def _normal_cos(pts_mm: np.ndarray, axis: int) -> float:
    """|cos| between the component's sheet normal (least-variance direction) and the log axis."""
    if len(pts_mm) < 3:
        return 1.0
    if len(pts_mm) > 200_000:
        pts_mm = pts_mm[:: len(pts_mm) // 200_000 + 1]
    w, v = np.linalg.eigh(np.cov((pts_mm - pts_mm.mean(axis=0)).T) + 1e-9 * np.eye(3))
    return abs(float(v[axis, 0]))


def _pts(lab, s, k, zooms) -> np.ndarray:
    return (np.argwhere(lab[s] == k) + [q.start for q in s]) * np.asarray(zooms, float)


def continues_along(piece: np.ndarray, s: Tuple[slice, ...], seeds: np.ndarray, axis: int) -> bool:
    """Whether the crack *seeds* run on past a core piece (bool array over the box *s*) along the log: in one of the
    CONTINUE_SLICES slices just before or after it, seeds lie within two voxels of at least CONTINUE_FRAC of its
    footprint (its projection onto the cross-section). A gallery network confined to a cross-section has no
    crack beyond it; a piece the redraw cut out of a check has the rest of the check there."""
    inpl = [i for i in range(3) if i != axis]
    lo = [max(s[j].start - 2, 0) for j in inpl]
    hi = [min(s[j].stop + 2, seeds.shape[j]) for j in inpl]
    f0 = piece.any(axis=axis)
    fp = np.zeros((hi[0] - lo[0], hi[1] - lo[1]), bool)
    r0, c0 = s[inpl[0]].start - lo[0], s[inpl[1]].start - lo[1]
    fp[r0:r0 + f0.shape[0], c0:c0 + f0.shape[1]] = f0
    n = int(fp.sum())
    if not n:
        return False
    zs = list(range(max(s[axis].start - CONTINUE_SLICES, 0), s[axis].start)) + \
        list(range(s[axis].stop, min(s[axis].stop + CONTINUE_SLICES, seeds.shape[axis])))
    for z in zs:
        idx = [slice(None)] * 3
        idx[axis] = z
        idx[inpl[0]] = slice(lo[0], hi[0])
        idx[inpl[1]] = slice(lo[1], hi[1])
        near = ndi.binary_dilation(np.asarray(seeds[tuple(idx)]), iterations=2)
        if int((near & fp).sum()) >= CONTINUE_FRAC * n:
            return True
    return False


def transverse(core: np.ndarray, zooms: Sequence[float], axis: int, exempt: Optional[np.ndarray] = None,
               seeds: Optional[np.ndarray] = None, continued: bool = False):
    """Core components that are thin networks confined to one cross-section (insect galleries): at most
    TRANSVERSE_ALONG_MM along the log, at least TRANSVERSE_ACROSS_MM across, sheet normal along the log, and (with
    *seeds*) not a piece of a crack that runs on along the log (`continues_along`). With *continued*, also the mask
    of those pieces of longer cracks: they are short along the log only because the redraw cut the crack there, so
    the size rules must spare them."""
    lab, k, sls = _components(core)
    keep = np.zeros(k + 1, bool)
    cont = np.zeros(k + 1, bool)
    spared = set(np.unique(lab[exempt & core]).tolist()) if exempt is not None else set()
    inpl = [i for i in range(3) if i != axis]
    for i, s in enumerate(sls, start=1):
        along = (s[axis].stop - s[axis].start) * zooms[axis]
        across = max((s[j].stop - s[j].start) * zooms[j] for j in inpl)
        if i not in spared and along <= TRANSVERSE_ALONG_MM and across >= TRANSVERSE_ACROSS_MM:
            keep[i] = _normal_cos(_pts(lab, s, i, zooms), axis) >= TRANSVERSE_COS
            if keep[i] and seeds is not None and continues_along(lab[s] == i, s, seeds, axis):
                keep[i], cont[i] = False, True
    return (keep[lab], cont[lab]) if continued else keep[lab]


def pith(core: np.ndarray, zooms: Sequence[float], axis: int, centre: np.ndarray, radius: np.ndarray) -> np.ndarray:
    lab, k, sls = _components(core)
    keep = np.zeros(k + 1, bool)
    inpl = [i for i in range(3) if i != axis]
    sp = np.array([zooms[i] for i in inpl])
    for i, s in enumerate(sls, start=1):
        if (s[axis].stop - s[axis].start) * zooms[axis] < PITH_ALONG_MM:
            continue
        vox = np.argwhere(lab[s] == i) + [q.start for q in s]
        zc = int(round(vox[:, axis].mean()))
        if not np.isfinite(radius[zc]):
            continue
        c = vox[:, inpl].mean(axis=0)
        if np.hypot(*((c - centre[zc]) * sp)) > PITH_R_FRAC * radius[zc]:
            continue
        order = np.argsort(vox[:, axis], kind="stable")
        zs, starts = np.unique(vox[order, axis], return_index=True)
        compact = True
        for part in np.split(vox[order][:, inpl], starts[1:]):
            if ((part.max(axis=0) - part.min(axis=0) + 1) * sp).max() > PITH_ACROSS_MM:
                compact = False
                break
        keep[i] = compact
    return keep[lab]


def under_bark_gap(core: np.ndarray, layer: Optional[np.ndarray], envelope: np.ndarray, zooms: Sequence[float],
                   axis: int, centre: np.ndarray) -> np.ndarray:
    """Core voxels of the air sheet under lifting bark: within BARK_NEAR_MM of the bark layer, near the outline,
    where the dark structure runs along the surface (its normal within 30 degrees of the radius). This takes the
    sheet with its partial-volume rims and stops at a radial crack that joins it; a check's mouth through the
    bark runs across the surface and stays crack."""
    from wood_seg.annotation.bark.layer import BARK

    out = np.zeros(core.shape, bool)
    if layer is None:
        return out
    inpl = [i for i in range(3) if i != axis]
    sp = np.array([zooms[i] for i in inpl])
    for z in np.flatnonzero(core.any(axis=tuple(inpl))):
        idx = [slice(None)] * 3
        idx[axis] = z
        idx = tuple(idx)
        bark = layer[idx] == BARK
        if not bark.any() or not np.all(np.isfinite(centre[z])):
            continue
        c = core[idx]
        cand = c & (ndi.distance_transform_edt(~bark, sampling=sp) <= BARK_NEAR_MM)
        cand &= ndi.distance_transform_edt(envelope[idx], sampling=sp) <= SHEET_DEPTH_MM
        if not cand.any():
            continue
        f = ndi.gaussian_filter(c.astype(np.float32), 1.0)
        gy, gx = ndi.sobel(f, axis=0), ndi.sobel(f, axis=1)
        sig = 1.5 / sp
        jyy, jxx, jxy = (ndi.gaussian_filter(g, sig) for g in (gy * gy, gx * gx, gx * gy))
        phi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
        rows, cols = np.nonzero(cand)
        dy, dx = (rows - centre[z][0]) * sp[0], (cols - centre[z][1]) * sp[1]
        rn = np.hypot(dy, dx) + 1e-6
        cosang = np.abs(np.sin(phi[rows, cols]) * dy / rn + np.cos(phi[rows, cols]) * dx / rn)
        sheet = cosang >= SHEET_COS
        sl = out[idx]
        sl[rows[sheet], cols[sheet]] = True
        # what is left of the crack inside the bark zone and never reaches deeper into the wood is the gap's
        # mouth through the bark or air in a rind fissure: background. A check's mouth continues into the wood.
        rest = c & ~sl
        zone = np.zeros(c.shape, bool)
        zone[rows, cols] = True
        lab, k = ndi.label(rest, np.ones((3, 3), bool))
        if k:
            outside_zone = np.bincount(lab[rest & ~zone], minlength=k + 1)
            confined = (outside_zone == 0)
            confined[0] = False
            sl |= confined[lab]
    return out


def unsplit_layer(layer: Optional[np.ndarray], ct: np.ndarray, labels: np.ndarray, axis: int,
                  zooms: Sequence[float]) -> Optional[np.ndarray]:
    """The bark layer with Bark on split-off sections (pieces of at least SPLIT_MM2 next to the log) that the models did
    not call bark set to Wood, as the background step undoes it: the layer's fragment rule takes such a half section for
    a loose bark plate, and the crack between the halves then reads as the gap under lifting bark (DUB_13, DUB_18)."""
    if layer is None:
        return layer
    from wood_seg.annotation.background import log_masks
    from wood_seg.annotation.bark.layer import BARK as LAYER_BARK, WOOD as LAYER_WOOD

    if not (layer == LAYER_BARK).any():
        return layer
    pieces = log_masks(ct, axis, zooms)[2]
    undo = pieces & (layer == LAYER_BARK) & (labels != 4)
    if not undo.any():
        return layer
    out = layer.copy()
    out[undo] = LAYER_WOOD
    return out


def codes(labels: np.ndarray, crack: np.ndarray, insect_from: np.ndarray, to_background: np.ndarray,
          material: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    old = labels == LABEL_CRACK
    out = np.zeros(labels.shape, np.uint8)
    removed = old & ~crack
    out[removed & material & envelope] = CODE_WOOD
    out[removed & ~(material & envelope)] = CODE_BACKGROUND
    if insect_from.any():
        out[old & ndi.binary_dilation(insect_from, STRUCT26, iterations=2)] = CODE_INSECT
    out[to_background] = CODE_BACKGROUND
    out[crack] = CODE_CRACK
    return out


def reverse_dropped(code: np.ndarray, masks) -> np.ndarray:
    """Insect components the user relabelled to crack that the redraw keeps less than half of go back to Insect
    (the models' label, and the user's Q4: a transverse network is insect), not to air (background) and wood."""
    out = code.copy()
    for m in masks:
        n = int(m.sum())
        if n and int((code[m] == CODE_CRACK).sum()) < 0.5 * n:
            out[m & np.isin(code, (CODE_WOOD, CODE_BACKGROUND))] = CODE_INSECT
    return out


def apply_codes(labels: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Removals first, then additions. Crack never overwrites Rot, Insect or ignore; Insect only Wood or Crack."""
    out = np.array(labels, np.uint8, copy=True)
    old = out == LABEL_CRACK
    out[old & (code == CODE_WOOD)] = LABEL_WOOD
    out[old & (code == CODE_BACKGROUND)] = 0
    out[(code == CODE_INSECT) & np.isin(labels, (LABEL_WOOD, LABEL_CRACK))] = LABEL_INSECT
    out[(code == CODE_CRACK) & np.isin(out, (0, 1, 2, 4, LABEL_CRACK))] = LABEL_CRACK
    return out


def _long_insect(labels: np.ndarray, zooms: Sequence[float], axis: int) -> np.ndarray:
    """Insect components touching a crack that run along the log: pieces of the crack the models called insect."""
    ins = labels == LABEL_INSECT
    if not ins.any():
        return ins
    near_crack = ndi.binary_dilation(labels == LABEL_CRACK, STRUCT26)
    lab, k, sls = _components(ins)
    keep = np.zeros(k + 1, bool)
    for i in np.unique(lab[near_crack & ins]):
        if i == 0:
            continue
        s = sls[i - 1]
        along = (s[axis].stop - s[axis].start) * zooms[axis]
        keep[i] = along >= LONG_INSECT_ALONG_MM or _normal_cos(_pts(lab, s, i, zooms), axis) <= LONG_INSECT_COS
    return keep[lab]


def crack_case(ct: np.ndarray, labels: np.ndarray, layer: Optional[np.ndarray], zooms: Sequence[float], axis: int,
               p: Params = Params(), extra_seeds: Optional[np.ndarray] = None,
               keep_crack: Optional[np.ndarray] = None, geom=None) -> Tuple[np.ndarray, Dict[str, float]]:
    """Codes for one volume, and what each rule did (voxel counts, crack volume before and after in mm³).
    *keep_crack*: voxels whose components the user kept as crack (spared from the transverse→insect rule).
    *geom*: (envelope, material, centre, radius) from `envelope_and_material`, if already computed."""
    env, mat, centre, radius = geom if geom is not None else envelope_and_material(ct, axis, zooms)
    air = air_level(ct, ~env)
    layer = unsplit_layer(layer, ct, labels, axis, zooms)
    seeds = (labels == LABEL_CRACK) | _long_insect(labels, zooms, axis)
    if extra_seeds is not None:
        seeds |= extra_seeds
    core, _ = redraw(ct, seeds, env, mat, zooms, axis, air, p)
    pith_m = pith(core, zooms, axis, centre, radius)
    core &= ~pith_m
    trans, cont = transverse(core, zooms, axis, exempt=keep_crack, seeds=seeds, continued=True)
    core &= ~trans
    sheet = under_bark_gap(core, layer, env, zooms, axis, centre)
    core &= ~sheet
    crack = finish(core, env, zooms, axis, p)
    if (cont & core).any():
        # pieces of a longer crack the redraw cut short: not dropped as too short (the review of 2026-10-19)
        crack |= finish(cont & core, env, zooms, axis, p, sizes=False)
    if keep_crack is not None and (keep_crack & core).any():
        # the user kept these as crack (a rejected reversal): not dropped as too short or too small either
        lab, _ = ndi.label(core, STRUCT26)
        crack |= finish(np.isin(lab, np.unique(lab[keep_crack & core])), env, zooms, axis, p, sizes=False)
        del lab
    code = codes(labels, crack, trans, sheet, mat, env)
    vox = float(np.prod(zooms))
    stats = {"air": air, "pith_vox": int(pith_m.sum()), "transverse_vox": int(trans.sum()),
             "under_bark_vox": int(sheet.sum()), "seed_vox": int(seeds.sum()),
             "crack_mm3_before": float((labels == LABEL_CRACK).sum() * vox), "crack_mm3_after": float(crack.sum() * vox),
             "to_insect_vox": int((code == CODE_INSECT).sum()), "to_wood_vox": int((code == CODE_WOOD).sum()),
             "to_background_vox": int((code == CODE_BACKGROUND).sum())}
    return code, stats
