"""Background and healthy wood from the CT's log geometry: the last labelling step before label 7.

The models label air as Healthy wood: in the image corners and around the scanner tube (litres on some logs: DUB_18
8.8 L, DUB_24 about 32 L, DUB_28 about 39 L) and as a one-voxel rim outside the log surface. CVAT did the same on whole
runs of slices of dub_5. This step sets Background and Healthy wood from the CT after every other class is decided,
so the user's priority (2026-10-11) holds: insect > crack > rot > bark > knot > background > healthy wood. It changes
only Background, Healthy wood and Knot voxels, and Knot only off the log.

Per slice, the log is the largest piece of material (CT above the Otsu air threshold, as for the bark) together with
every other piece of at least PIECE_MM2 within PIECE_GAP_MM of it (a section split by a wide crack), closed with a
CLOSE_MM disc and filled (the bark's envelope). On the logs and parts (2026-10-13) split-off pieces measured
1,000-28,000 mm2 at 1-2 mm from the main piece, loose bark plates at most 960 mm2, and the scanner support 20-35 mm off
the log. Then:

- a split-off piece of at least SPLIT_MM2 that the bark layer made Bark gets back its label from before the layer
  (*before*): the layer's "fragment" rule (a loose piece near the log, darker than its median) took whole sectors of
  split sections as bark (224 cm3 on dub_37_part4, 2 slices of DUB_13). Those pieces measured 13,300-14,400 mm2 and
  the log's grey (-1 to -30 HU against it); lifted bark plates, which stay Bark, at most 2,144 mm2 and 84-223 HU darker.
  Only a piece the layer made mostly Bark (SPLIT_BARK_SHARE of it on the slice) is undone: since round 9 (2026-12-01)
  `bark.refine` joins split-off halves and gives them a ring of bark at their outer edge (DUB_18: 10-25 % of the
  piece), which stays;

- off the log, Healthy wood and Knot become Background (air, the scanner cradle);
- log material labelled Background becomes Healthy wood;
- an air pocket inside the log (labelled Background or Healthy wood) whose shell is mostly Rot becomes Rot: air
  enclosed in rot is rot (the user's Q3, 2026-10-11);
- a closed air pocket thicker than CAVITY_MM labelled Healthy wood becomes Background. Whether such cavities with
  sound walls are something else was the user's open question, answered 2026-11-14: a closed pocket in the wood is a
  defect (`voids` step 4); thinner voids are left to the crack step;
- a closed Background speck smaller than SPECK_MM3 inside wood becomes Healthy wood (the component pipeline's
  1 mm3 minimum: below it a hole is a few voxels of noise);
- then the air left inside the log goes to the defect it belongs to (`annotation.voids`, 2026-10-19): insect
  galleries, cracks, rotten or hollow knots by the labels around it, speckle with sound walls to tissue, and the
  rulings on single voids (configs/rulings/voids.json);
- last, a closed bubble of Background of at most BUBBLE_MM3 surrounded by bark (BUBBLE_BARK) is bark (`air_in_bark`),
  then a closed piece of Healthy wood of at most ISLAND_MM3 surrounded mostly by bark is bark (`wood_in_bark`).
- the mouth of a crack that opens at the surface is Crack (`crack_mouths`, round 4, 2026-11-12: the user drew it on 11
  pins of DUB_4 alone, and in every round before): per cross-section, in the bark's polar frame (rows = depth under
  the smoothed outline, columns = angle) a radial crack is a column; from the top of each crack MOUTH_MM deep or less,
  the air above it up to MOUTH_UP_MM outside the smoothed outline, through air only and widening at most MOUTH_DEG on
  each side (a drying check is a wedge), then only air joined to the crack in the cross-section. A gap under lifting
  bark that the crack opens into is Crack only over the crack's own width (the user's lines across it, DUB_4 #65/#77).
  The outline here is the log's with its cracks, closed over MOUTH_CLOSE_MM: the log's mask leaves a wide crack and
  its notch out, the outline dipped into the notch and the mouth ended at the crack's end, short of the line between
  its lips (DUB_13 #5/#19/#20); a notch much wider than MOUTH_CLOSE_MM keeps a sliver under that line (12 mm: 2.8 mm
  in the middle), as a larger disc would also bridge the bark's furrows;
- last, defects that touch are decided as one object (`annotation.reconcile`, review 2, 2026-10-25): insect and crack
  by their length along the log, crack in decayed tissue becomes rot, rot on a crack through a sound knot crack.

Slices with no log (beyond the scanned length) are left alone; label 7 is written afterwards.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import MIN_LOG_VOXELS, STRUCT8, _envelope, air_threshold

BACKGROUND, WOOD, KNOT, ROT, BARK = 0, 1, 2, 3, 4
CLOSE_MM = 5.0
PIECE_MM2 = 1000.0
PIECE_GAP_MM = 10.0
SPLIT_MM2 = 5000.0
SPLIT_BARK_SHARE = 0.5
CAVITY_MM = 6.0
SPECK_MM3 = 1.0
ROT_SHELL = 0.5
ISLAND_MM3 = 30.0
ISLAND_BARK = 0.6
BUBBLE_MM3 = 30.0
BUBBLE_BARK = 0.8
MOUTH_MM = 12.0
MOUTH_UP_MM = 0.5
MOUTH_DEG = 30.0
MOUTH_CLOSE_MM = 8.0
CRACK = 5
S26 = np.ones((3, 3, 3), bool)
PARAMS = {"close_mm": CLOSE_MM, "piece_mm2": PIECE_MM2, "piece_gap_mm": PIECE_GAP_MM, "split_mm2": SPLIT_MM2,
          "split_bark_share": SPLIT_BARK_SHARE,
          "cavity_mm": CAVITY_MM,
          "speck_mm3": SPECK_MM3, "rot_shell": ROT_SHELL, "island_mm3": ISLAND_MM3, "island_bark": ISLAND_BARK,
          "bubble_mm3": BUBBLE_MM3, "bubble_bark": BUBBLE_BARK, "mouth_mm": MOUTH_MM, "mouth_up_mm": MOUTH_UP_MM,
          "mouth_deg": MOUTH_DEG,
          "mouth_close_mm": MOUTH_CLOSE_MM}


def log_slice(material: np.ndarray, spacing: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """One cross-section's log (the largest material piece and the big pieces near it, closed and filled), and the
    material of the joined pieces of at least SPLIT_MM2 (split-off parts of the section); None without a log."""
    lab, k = ndi.label(material, structure=STRUCT8)
    if not k:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    main = int(np.argmax(sizes))
    if sizes[main] < MIN_LOG_VOXELS:
        return None
    joined = lab == main
    big = [i for i in np.flatnonzero(sizes * float(np.prod(spacing)) >= PIECE_MM2) if i != main]
    while big:
        dist = ndi.distance_transform_edt(~joined, sampling=spacing)
        near = [i for i in big if float(ndi.minimum(dist, lab, i)) <= PIECE_GAP_MM]
        if not near:
            break
        joined |= np.isin(lab, near)
        big = [i for i in big if i not in near]
    split = np.isin(lab, [i for i in np.flatnonzero(sizes * float(np.prod(spacing)) >= SPLIT_MM2) if i != main])
    return _envelope(joined, spacing, CLOSE_MM), split & joined


def log_masks(ct: np.ndarray, axis: int, zooms: Sequence[float], thr: Optional[float] = None
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(log, material, split pieces, has_log): the log per slice, CT above the air threshold, the material of the
    pieces joined to the largest one, and the slices that have a log."""
    sp = np.array([z for i, z in enumerate(zooms) if i != axis], float)
    thr = air_threshold(ct) if thr is None else thr
    log = np.zeros(ct.shape, bool)
    mat = np.zeros(ct.shape, bool)
    pieces = np.zeros(ct.shape, bool)
    has = np.zeros(ct.shape[axis], bool)
    if thr is None:
        return log, mat, pieces, has
    for z in range(ct.shape[axis]):
        m = np.asarray(slice_of(ct, axis, z)) > thr
        slice_of(mat, axis, z)[...] = m
        one = log_slice(m, sp)
        if one is not None:
            slice_of(log, axis, z)[...] = one[0]
            slice_of(pieces, axis, z)[...] = one[1]
            has[z] = True
    return log, mat, pieces, has


def _shell_counts(lab: np.ndarray, n: int, masks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per component of *lab*: how many voxels of its 26-neighbour shell fall in each mask."""
    grown = ndi.grey_dilation(lab, footprint=S26)
    shell = (grown > 0) & (lab == 0)
    out = {"shell": np.bincount(grown[shell], minlength=n + 1)}
    for name, m in masks.items():
        out[name] = np.bincount(grown[shell & m], minlength=n + 1)
    return out


def apply(labels: np.ndarray, ct: np.ndarray, axis: int, zooms: Sequence[float], thr: Optional[float] = None,
          before: Optional[np.ndarray] = None, layer: Optional[np.ndarray] = None, voids: bool = True,
          rulings: Sequence[dict] = (), reconcile: bool = True, gap: Optional[np.ndarray] = None,
          mouths: Optional[np.ndarray] = None, pockets: Optional[np.ndarray] = None,
          gallery_crack: Optional[np.ndarray] = None, spare_insect: Optional[np.ndarray] = None,
          spare_crack: Optional[np.ndarray] = None, gallery_wood_mm: Optional[float] = None,
          seen_wood: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """The labels with Background and Healthy wood set from the CT; and voxel counts per rule.

    *before*, *layer*: the labels before the bark layer and the layer, to undo the layer's Bark on split-off pieces.
    *voids*: then assign the air left inside the log (`annotation.voids`), with *rulings* on single voids.
    *reconcile*: then decide touching defects as one object (`annotation.reconcile`); *gap*: the redrawn crack.
    *mouths*: a boolean volume that gets the voxels `crack_mouths` made Crack (the pins read the labels without them).
    *gallery_wood_mm*: the voids' gallery step's reach from the wood (`voids.galleries`; None: GAL_WOOD_MM)."""
    if labels.shape != ct.shape:
        raise ValueError(f"labels {labels.shape} and CT {ct.shape} differ")
    zooms = tuple(float(z) for z in zooms)
    vox = float(np.prod(zooms))
    thr = air_threshold(ct) if thr is None else thr
    log, mat, pieces, has = log_masks(ct, axis, zooms, thr)
    region = np.zeros(labels.shape, bool)
    for z in np.flatnonzero(has):
        slice_of(region, axis, z)[...] = True
    out = np.array(labels, np.uint8, copy=True)
    stats: Dict[str, int] = {"split_piece_restored": 0}
    if before is not None and layer is not None:
        from wood_seg.annotation.bark.layer import BARK as LAYER_BARK

        lb = layer == LAYER_BARK
        whole = np.zeros(pieces.shape, bool)              # pieces the layer made mostly bark (the fragment rule)
        for z in np.flatnonzero(pieces.any(axis=tuple(k for k in range(3) if k != axis))):
            P = np.asarray(slice_of(pieces, axis, z))
            pl, k = ndi.label(P, structure=STRUCT8)
            if not k:
                continue
            n_all = np.bincount(pl.ravel(), minlength=k + 1)
            n_bark = np.bincount(pl[np.asarray(slice_of(lb, axis, z))], minlength=k + 1)
            share = n_bark / np.maximum(n_all, 1)
            share[0] = 0
            slice_of(whole, axis, z)[...] = share[pl] >= SPLIT_BARK_SHARE
        undo = whole & lb & (out == BARK) & (before != BARK)
        del whole, lb
        out[undo] = before[undo]
        stats["split_piece_restored"] = int(undo.sum())
    del pieces

    off = region & ~log & np.isin(out, (WOOD, KNOT))
    out[off] = BACKGROUND
    stats["off_log_to_background"] = int(off.sum())

    inside = region & log
    to_wood = inside & mat & (out == BACKGROUND)
    out[to_wood] = WOOD
    stats["material_to_wood"] = int(to_wood.sum())

    # air pockets inside the log
    void = inside & ~mat & np.isin(out, (BACKGROUND, WOOD))
    lab, n = ndi.label(void, S26)
    stats.update(air_in_rot_to_rot=0, cavity_to_background=0, speck_to_wood=0, cavities=[])
    if n:
        sc = _shell_counts(lab, n, {"rot": out == ROT, "outside": ~inside})
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        in_rot = (sc["rot"] >= ROT_SHELL * np.maximum(sc["shell"], 1)) & (sc["outside"] == 0)
        in_rot[0] = False
        m = in_rot[lab]
        out[m] = ROT
        stats["air_in_rot_to_rot"] = int(m.sum())
        # closed pockets that can hold a ball CAVITY_MM across
        min_vox = (math.pi / 6) * CAVITY_MM ** 3 / vox
        cand = np.flatnonzero((sizes >= min_vox) & (sc["outside"] == 0) & ~in_rot)
        cand = cand[cand > 0]
        objs = ndi.find_objects(lab)
        for i in cand:
            o = objs[i - 1]
            comp = lab[o] == i
            pad = np.pad(comp, 1)
            thick = 2 * float(ndi.distance_transform_edt(pad, sampling=zooms).max())
            if thick > CAVITY_MM:
                w = comp & (out[o] == WOOD)
                out[o][w] = BACKGROUND
                stats["cavity_to_background"] += int(w.sum())
                centre = [int(round(float(x))) + s.start for x, s in zip(np.argwhere(comp).mean(axis=0), o)]
                stats["cavities"].append({"centre": centre, "mm3": round(float(comp.sum()) * vox, 1),
                                          "thick_mm": round(thick, 1), "wood_mm3": round(float(w.sum()) * vox, 1)})
    del lab, void

    # background specks in wood
    hole = inside & (out == BACKGROUND)
    lab, n = ndi.label(hole, S26)
    if n:
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        sc = _shell_counts(lab, n, {"wood": out == WOOD, "outside": ~inside})
        speck = (sizes * vox < SPECK_MM3) & (sc["outside"] == 0) & (sc["wood"] * 2 > sc["shell"])
        speck[0] = False
        m = speck[lab]
        out[m] = WOOD
        stats["speck_to_wood"] = int(m.sum())
    del lab, hole
    if voids and thr is not None:
        from wood_seg.annotation import voids as voids_mod

        if pockets is None:                      # the voxels `voids` step 4 makes a defect (set in place when given)
            pockets = np.zeros(out.shape, bool)
        out, stats["voids"] = voids_mod.apply(out, ct, inside, zooms, thr, layer=layer, rulings=rulings, axis=axis,
                                              pockets=pockets, gallery_crack=gallery_crack, seen_wood=seen_wood,
                                              **({} if gallery_wood_mm is None else {"gallery_wood_mm": gallery_wood_mm}))
    if voids and thr is not None:
        out, stats["crack_mouth"] = crack_mouths(out, ct, inside, axis, zooms, thr, mark=mouths)
    if reconcile and thr is not None:
        from wood_seg.annotation import reconcile as reconcile_mod
        from wood_seg.annotation import voids as voids_mod

        air = voids_mod.air_level(ct, inside)
        w = np.asarray(ct)[out == WOOD]
        wood = float(np.median(w[:: max(w.size // 1_000_000, 1)])) if w.size else float(thr)
        del w
        out, stats["reconcile"] = reconcile_mod.apply(out, ct, zooms, axis, air, wood, gap=gap,
                                                      quiet=(pockets if seen_wood is None else pockets | seen_wood)
                                                      if voids else None,
                                                      spare_insect=spare_insect, spare_crack=spare_crack)
    out, stats["air_in_bark"] = air_in_bark(out, inside, zooms, layer)
    out, stats["wood_in_bark"] = wood_in_bark(out, zooms, layer)
    return out, stats


def mouth_polar(crack: np.ndarray, air: np.ndarray, dep: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """The mouths of the cracks of one polar image (rows = depth under the smoothed outline, *dep* in mm; columns =
    angle; *rs* the outline's radius per column, mm): from MOUTH_MM deep upward, the air above a crack, through air
    only, widening by MOUTH_DEG on each side (module doc)."""
    n = crack.shape[1]
    out = np.zeros(crack.shape, bool)
    rows = np.flatnonzero((dep >= -MOUTH_UP_MM) & (dep <= MOUTH_MM))
    if not rows.size or not crack[rows].any():
        return out
    col_mm = float(np.median(rs)) * 2 * np.pi / n
    step = math.tan(math.radians(MOUTH_DEG)) * float(abs(dep[1] - dep[0])) / max(col_mm, 1e-6)
    allowed = np.zeros(n, bool)
    spread = 0.0
    for k in rows[::-1]:                                   # from deep up to the outline
        allowed |= crack[k]
        if allowed.any():
            spread += step
            while spread >= 1.0:
                allowed = allowed | np.roll(allowed, 1) | np.roll(allowed, -1)
                spread -= 1.0
        out[k] = allowed & air[k] & ~crack[k]
        allowed &= air[k] | crack[k]                       # the mouth goes on through air only
    return out


def _closed(m: np.ndarray, sp: Sequence[float], r_mm: float) -> np.ndarray:
    """*m* closed over *r_mm* (a disc, by distance), holes filled: a notch narrower than 2 *r_mm* is bridged."""
    if not m.any():
        return m
    grown = ndi.distance_transform_edt(~m, sampling=sp) <= r_mm
    return ndi.binary_fill_holes(ndi.distance_transform_edt(grown, sampling=sp) > r_mm) | m


def crack_mouths(labels: np.ndarray, ct: np.ndarray, inside: np.ndarray, axis: int, zooms: Sequence[float],
                 thr: float, mark: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """The mouth of each crack that opens at the surface becomes Crack (module doc): Background air inside the log,
    joined to the crack in its cross-section; *mark* (boolean, the labels' shape) gets those voxels."""
    from wood_seg.annotation.bark.refine import N_THETA, polar_frame, unwrap

    sp = [float(z) for i, z in enumerate(zooms) if i != axis]
    out = labels
    total = 0
    for z in range(labels.shape[axis]):
        L = slice_of(out, axis, z)
        crack = L == CRACK
        if not crack.any():
            continue
        ins = _closed(np.asarray(slice_of(inside, axis, z), bool) | crack, sp, MOUTH_CLOSE_MM)
        fr = polar_frame(ins, sp)
        if fr is None:
            continue
        c, th, rs = fr
        air = (np.asarray(slice_of(ct, axis, z), np.float32) < thr)
        dep, Pc = unwrap(crack.astype(np.uint8), c, th, rs, sp, order=0)
        _, Pa = unwrap(air.astype(np.uint8), c, th, rs, sp, order=0)
        m = mouth_polar(Pc > 0, Pa > 0, dep, rs)
        if not m.any():
            continue
        m = ndi.binary_dilation(m, np.ones((3, 3), bool)) & (Pa > 0)       # the voxel grid is coarser than the frame
        cand = ins & air & (L == BACKGROUND)
        rows, cols = np.nonzero(cand)
        if not rows.size:
            continue
        dy, dx = (rows - c[0]) * sp[0], (cols - c[1]) * sp[1]
        j = np.rint(np.mod(np.arctan2(dy, dx), 2 * np.pi) / (2 * np.pi) * N_THETA).astype(int) % N_THETA
        r = np.rint((rs[j] - np.hypot(dy, dx) - dep[0]) / (dep[1] - dep[0])).astype(int)
        ok = (r >= 0) & (r < m.shape[0])
        hit = np.zeros(L.shape, bool)
        hit[rows[ok], cols[ok]] = m[r[ok], j[ok]]
        if not hit.any():
            continue
        lab, n = ndi.label(hit | crack, STRUCT8)
        keep = np.zeros(n + 1, bool)
        keep[np.unique(lab[crack])] = True
        keep[0] = False
        add = hit & keep[lab]
        L[add] = CRACK
        if mark is not None:
            slice_of(mark, axis, z)[add] = True
        total += int(add.sum())
    return out, total


def air_in_bark(labels: np.ndarray, inside: np.ndarray, zooms: Sequence[float], layer: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, int]:
    """A closed bubble of Background of at most BUBBLE_MM3 whose shell is at least BUBBLE_BARK bark is bark (the user's
    note on DUB_14, 2026-10-28: "bark should rarely have small blibs / bubbles"; their bark drawings on DUB_2/4/14/16
    lie on such pockets; air between bark plates is bark's, 2026-10-26), where the layer says bark or, as it does for
    air (it is the material's), outside; the voxels changed. A pocket at the cambium (wood around it too) or open to the outside stays. Without a layer, nothing."""
    out = labels
    if layer is None:
        return out, 0
    from wood_seg.annotation.bark.layer import BARK as LAYER_BARK, OUTSIDE as LAYER_OUTSIDE

    lab, n = ndi.label(inside & (out == BACKGROUND), S26)
    if not n:
        return out, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sc = _shell_counts(lab, n, {"bark": out == BARK, "outside": ~inside})
    turn = (sizes * float(np.prod(zooms)) <= BUBBLE_MM3) & (sc["outside"] == 0) & \
        (sc["bark"] >= BUBBLE_BARK * np.maximum(sc["shell"], 1))
    turn[0] = False
    m = turn[lab] & np.isin(np.asarray(layer), (LAYER_BARK, LAYER_OUTSIDE))
    out[m] = BARK
    return out, int(m.sum())


def wood_in_bark(labels: np.ndarray, zooms: Sequence[float], layer: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, int]:
    """A closed piece of Healthy wood of at most ISLAND_MM3 whose shell is at least ISLAND_BARK bark is bark (the user's
    pins of 2026-10-28 on DUB_14: "bark should rarely have small blobs or lines of healthy wood within it"), where the
    bark layer does not say wood (Bark exists only inside the layer); the voxels changed. Without a layer, nothing."""
    out = labels
    if layer is None:
        return out, 0
    from wood_seg.annotation.bark.layer import WOOD as LAYER_WOOD

    lab, n = ndi.label(out == WOOD)
    if n < 2:
        return out, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    small = np.flatnonzero((sizes <= ISLAND_MM3 / float(np.prod(zooms))) & (np.arange(n + 1) > 0))
    if not small.size:
        return out, 0
    keep = np.zeros(n + 1, bool)
    keep[small] = True
    isl = np.where(keep[lab], lab, 0)
    del lab
    grown = ndi.grey_dilation(isl, footprint=ndi.generate_binary_structure(3, 1))
    shell = (grown > 0) & (isl == 0)
    tot = np.bincount(grown[shell], minlength=n + 1)
    bark = np.bincount(grown[shell & (out == BARK)], minlength=n + 1)
    del grown, shell
    turn = np.zeros(n + 1, bool)
    turn[small] = bark[small] >= ISLAND_BARK * np.maximum(tot[small], 1)
    m = turn[isl] & (np.asarray(layer) != LAYER_WOOD)
    out[m] = BARK
    return out, int(m.sum())
