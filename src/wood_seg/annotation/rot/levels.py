"""Nested rot outlines per voxel, rot objects, their kinds, and the proposed choices.

Levels: CORE = the consensus says rot (today's labels), WIDE = either model says rot, SOFT = the two
models' mean rot probability is at least ``soft_t`` (only where probability maps exist). A voxel holds
the tightest level containing it, so a choice of WIDE means CORE + WIDE voxels. An object is a
26-connected component of all levels; its choice applies to all its voxels.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from wood_seg import config
from wood_seg.annotation import consensus
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.components import STRUCT26

ROT, KNOT = 3, 2
CORE, WIDE, SOFT = 1, 2, 3
NAMES = {CORE: "core", WIDE: "wide", SOFT: "soft"}
CODES = {v: k for k, v in NAMES.items()}
CHOICES = ("core", "wide", "soft", "not rot")
# Logs with the dark, dried sapwood band under the bark (not rot, Q1): no WIDE growth near the surface.
DRIED = frozenset({"DUB_14", "DUB_16", "DUB_17", "DUB_18", "DUB_22", "DUB_23", "DUB_36", "DUB_40"})
NEAR_SURFACE_MM = 15.0
DRIED_WIDE_MAX_MM3 = 100.0
SMALL_CORE_MM = 3.0           # Q4: a dark knot centre thinner than this is knot
BIG_MM3 = 2000.0
N_SAMPLES = 32
SHELL_CLASSES = {"wood": 1, "knot": 2, "crack": 5, "bark": 4, "background": 0, "insect": 6}


def level_map(voters: Sequence[np.ndarray], probs: Optional[Sequence[np.ndarray]] = None,
              soft_t: float = 0.3) -> np.ndarray:
    """uint8 per voxel: 0, CORE, WIDE or SOFT (the tightest level that contains it)."""
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    out = np.zeros(voters[0].shape, np.uint8)
    if probs:
        mean = np.zeros(out.shape, np.uint16)
        for p in probs:
            mean += p
        out[mean >= soft_t * 255 * len(probs)] = SOFT
        del mean
    wide = np.zeros(out.shape, bool)
    for v in voters:
        wide |= v == ROT
    out[wide] = WIDE
    out[cons == ROT] = CORE
    return out


def objects(levels: np.ndarray) -> Tuple[np.ndarray, int]:
    lab, n = ndimage.label(levels > 0, structure=STRUCT26)
    return lab.astype(np.int32, copy=False), int(n)


def _thickness_mm(mask: np.ndarray, zooms, axis: int) -> float:
    """Largest in-plane diameter of an inscribed disk, in mm (one voxel across = one voxel size)."""
    sp = [zooms[a] for a in range(3) if a != axis]
    best = 0.0
    for z in range(mask.shape[axis]):
        m = slice_of(mask, axis, z)
        if m.any():
            best = max(best, float(ndimage.distance_transform_edt(np.pad(m, 1), sampling=sp).max()))
    return max(2 * best - min(sp), 0.0)


class _Envelope:
    """The convex hull of the log's cross-section per slice: cavities, and cracks open to the surface,
    lie inside it; the scanner cradle beside the log does not."""

    def __init__(self, material: np.ndarray, axis: int):
        self.material, self.axis = material, axis
        self.cache: Dict[int, np.ndarray] = {}

    def __call__(self, z: int) -> np.ndarray:
        if z not in self.cache:
            from skimage.morphology import convex_hull_image

            m = slice_of(self.material, self.axis, z)
            self.cache[z] = convex_hull_image(m) if m.any() else None    # None: a slice the layer left alone
        return self.cache[z]


class _Depth:
    """Depth below the log surface (mm) per slice, computed when first needed."""

    def __init__(self, inside: np.ndarray, zooms, axis: int):
        self.inside, self.axis = inside, axis
        self.sp = [zooms[a] for a in range(3) if a != axis]
        self.cache: Dict[int, np.ndarray] = {}

    def __call__(self, z: int) -> np.ndarray:
        if z not in self.cache:
            m = ndimage.binary_fill_holes(slice_of(self.inside, self.axis, z))
            self.cache[z] = ndimage.distance_transform_edt(m, sampling=self.sp).astype(np.float32)
        return self.cache[z]


def describe(case: str, levels: np.ndarray, lab: np.ndarray, n: int, cons: np.ndarray, ct: np.ndarray,
             zooms, axis: int, log_material: Optional[np.ndarray] = None) -> List[dict]:
    """One record per object: id, volumes per level, geometry, shell classes, depth, kinds, samples.

    *log_material* (the bark layer's wood + bark) marks objects off the log, such as the scanner cradle,
    as ``outside_log``; without it no object is."""
    vox = float(np.prod(zooms))
    depth = _Depth(cons > 0, zooms, axis)
    envelope = _Envelope(log_material, axis) if log_material is not None else None
    has_soft = bool((levels == SOFT).any())
    recs = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == k
        lv = levels[sl][m]
        counts = np.bincount(lv, minlength=4)
        vol = {"core": counts[CORE] * vox, "wide": (counts[CORE] + counts[WIDE]) * vox}
        if has_soft:
            vol["soft"] = float(counts[1:].sum() * vox)
        pad = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, d)) for s, d in zip(sl, lab.shape))
        mp = lab[pad] == k
        shell = ndimage.binary_dilation(mp, STRUCT26) & ~mp
        cls = cons[pad][shell]
        shell_frac = {name: float((cls == c).mean()) if cls.size else 0.0 for name, c in SHELL_CLASSES.items()}
        core_m = m & (levels[sl] == CORE)
        thick = _thickness_mm(core_m if core_m.any() else m, zooms, axis)
        coords = np.nonzero(m)
        full = [coords[d] + sl[d].start for d in range(3)]
        zs = np.unique(full[axis])
        dmin = float("inf")
        n_out = n_untouched = 0
        inplane = [d for d in range(3) if d != axis]
        for z in zs:
            sel = full[axis] == z
            dmin = min(dmin, float(depth(int(z))[full[inplane[0]][sel], full[inplane[1]][sel]].min()))
            if envelope is not None:
                hull = envelope(int(z))
                if hull is None:
                    n_untouched += int(sel.sum())
                else:
                    n_out += int((~hull[full[inplane[0]][sel], full[inplane[1]][sel]]).sum())
        n_vox = max(int(m.sum()), 1)
        outside_frac = n_out / max(n_vox - n_untouched, 1)
        untouched_frac = n_untouched / n_vox
        flat = np.ravel_multi_index(full, lab.shape)
        samples = flat[np.linspace(0, flat.size - 1, min(N_SAMPLES, flat.size)).round().astype(int)]
        along = (sl[axis].stop - sl[axis].start) * zooms[axis]
        cross = max((sl[d].stop - sl[d].start) * zooms[d] for d in inplane)
        kinds = []
        if untouched_frac >= 0.5:          # mostly beyond the valid scan range: label 7 there
            kinds.append("scan_end")
        if outside_frac >= 0.5:
            kinds.append("outside_log")
        if counts[CORE] == 0:
            kinds.append("one_model")
        if dmin < NEAR_SURFACE_MM:
            kinds.append("near_surface")
        if shell_frac["knot"] >= 0.6 and thick < SMALL_CORE_MM:
            kinds.append("small_knot_core")
        elif shell_frac["knot"] >= 0.2 and thick <= SMALL_CORE_MM and along >= max(15.0, 2 * cross):
            kinds.append("seam")
        if vol["wide"] >= BIG_MM3:
            kinds.append("big")
        extra = vol["wide"] - vol["core"]
        if extra > 0.25 * vol["wide"] and extra > 200.0:
            kinds.append("differs")
        recs.append({
            "id": f"{case}:r{k}", "case": case, "k": k,
            "bbox": [[s.start, s.stop] for s in sl],
            "centroid": [float(c.mean()) for c in full],
            "vol_mm3": {key: round(float(v), 2) for key, v in vol.items()},
            "thickness_mm": round(thick, 2), "depth_mm": round(dmin, 2), "outside_frac": round(outside_frac, 3),
            "along_mm": round(along, 1), "cross_mm": round(cross, 1),
            "shell": {key: round(v, 3) for key, v in shell_frac.items()},
            "kinds": kinds, "samples": samples.astype(int).tolist(),
        })
    return recs


def propose_log(case: str, records: List[dict]) -> str:
    """WIDE, except CORE on a dried-sapwood log where WIDE adds rot near the surface (Q1)."""
    if case in DRIED:
        near = sum(r["vol_mm3"]["wide"] - r["vol_mm3"]["core"] for r in records if "near_surface" in r["kinds"])
        if near > DRIED_WIDE_MAX_MM3:
            return "core"
    return "wide"


def propose_object(rec: dict, log_level: str) -> str:
    """The log's level, except a small dark knot centre, which is knot (Q4), anything off the log
    (the scanner cradle: you deleted such rot twice), and rot the component filter deleted."""
    return "not rot" if {"small_knot_core", "outside_log", "filter_deleted"} & set(rec["kinds"]) else log_level
