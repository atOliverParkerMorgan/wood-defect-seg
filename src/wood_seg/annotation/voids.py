"""Air inside the log takes the class of the defect it belongs to (the review of the final labels, 2026-10-19).

After the background step, Background inside the log is CT below the Otsu air threshold that no class claimed. The
review found that most of it is one of these:

- speckle in the dried band under the bark of stored logs (DUB_16/23/4/17/22/40): single voxels at about -650 HU
  among tissue at about -450, i.e. low-density tissue at partial volume, not voids;
- the open middle of an insect gallery whose ends the models called Insect (DUB_14, DUB_18, DUB_23);
- air inside a decayed knot whose shell is rot, knot and crack (DUB_15): air enclosed in rot is rot (the user's
  Q3), and a hollow knot centre of at least 3 mm is rot (Q4);
- the open air of a crack wider than the redraw's gap + margin (dub_37_part2, DUB_23);
- a few large objects that need a look each (DUB_36: a hollow knot of 300 cm3 and a lattice of cube-shaped voids,
  brown cubical rot by appearance): rulings, see below.

Steps, changing only Background voxels inside the log (the background step's log mask):

1. Per 26-connected component of that air, from the labels of its one-voxel shell:
   - outside the log at least SURFACE_SHARE of the shell: a furrow or a mouth open to the surface, left as it is,
     so the air/bark edge of the log does not move;
   - bark at least SURFACE_SHARE: the gap under lifting bark, Background (the bark convention), step 3 for speckle;
   - a sheet (wide in two directions, its spread along the middle principal axis at least SHEET_MID_SD_MM and along
     the thinnest at most SHEET_THIN_SD_MM, a gap up to about 3 mm) deeper than SHEET_MM -> Crack, whatever it touches: the open air of a
     check or shake (DUB_18: a split through the pith, end checks the transverse rule had cut into insect slabs);
     a gallery is long in one direction only;
   - insect at least INSECT_SHARE of the shell (and INSECT_MIN voxels), and at least as much as crack -> Insect: a
     gallery's open middle touches the models' insect only at its ends (DUB_14: 7 % of the shell);
   - rot at least ENCLOSED of the shell (air enclosed in rot, the user's Q3, as in the background step), or rot at
     least ROT_IN_KNOT and rot + knot at least KNOT_ROT_ENCLOSED (air inside a decayed knot) -> Rot. Air that only
     touches rot stays with the rules below: a crack that continues into sound wood is crack (Q3);
   - knot at least ENCLOSED (a hollow knot centre): Rot when at least HOLLOW_MM thick, else Knot;
   - crack at least CRACK_SHARE -> Crack, unless most of the void lies within SHEET_MM of the log's surface and runs
     along it (its sheet normal within 45 degrees of the radius): there it is the gap under lifting bark, or a shallow
     shake the bark layer missed, and stays Background ("near_surface"; dub_37_part2: 13 cm3 of gap along the surface
     that one radial crack touches). A crack mouth running across the surface stays Crack (review 2, 2026-10-27: the
     mouth of DUB_13's wide split had been left Background);
   - a small closed hole with sound walls or under the bark (HOLE_MM3, HOLE_MIN_MM to HOLE_INPLANE_MM across and
     roughly round, HOLE_ROUND, in the cross-section; not a sheet; at least HOLE_AIR_SHARE clear air, which speckle is
     not) -> Insect, with its partial-volume rim (slit-like pockets at the bottom of bark furrows are not holes): the user's pins of 2026-10-26 (77 on
     Background, DUB_14/40/23/4/18/17/36) call such holes in the sapwood and at the bark/wood boundary insect damage;
     a long gap along the surface under lifting bark is wide in the cross-section and stays Background;
   - otherwise the component has sound walls: up to WALLED_MAX_MM3 a closed pocket ("pocket": steps 1b, 3, then 4),
     above it ("walled", DUB_4's 1,231 cm3 that is the outside air at the scan's end) step 1b, then step 3;
   - a gap under the bark that is a short gallery at the cambium (closed, at most GALLERY_INPLANE_MM across in the
     cross-section and GALLERY_ALONG_MM along the log, mostly clear air) -> Insect ("gallery", round 5).
1b. A walled component (or a gap under the bark) of at least SPLIT_MIN voxels is split (the user's pins of 2026-10-28):
   on the dark-band logs most of such "air" is dim tissue, and a single component ran through the dried band and under
   the bark (DUB_16's areas "this is healthy wood" on the band; DUB_4's edge, where the wood is darker). Air is a core of
   at least CORE_MIN voxels of nearly pure air (below air + CORE_DEEP of the way to the air threshold; noise in the band
   does not get there) and the voxels next to it; the rest of the component is tissue and takes the tissue class
   around it. The pockets of air left are not tested as holes: the user's insect pins on such pockets (51 on DUB_14/
   16/4) sit on voids about 9 mm across and 18 mm along the log at the cambium, and no size, shape or air test kept
   them while leaving out the 17,000 other pockets on six logs (2026-10-29); the pins make them Insect.
2. Rulings (`rulings`, configs/rulings/voids.json): the component holding a ruling's point gets the ruling's class
   instead; with region "decayed" the class covers the component closed with a DECAY_CLOSE_MM ball (the walls between
   its voids too), over Healthy wood, Crack and Background only.
3. Speckle in walled components and gaps under the bark: a voxel that is not clear air itself (above the midpoint
   between air and the air threshold), with at least SPECK_NEIGHBOURS of its 26 neighbours above the threshold and a
   3x3x3 mean above it, sits in tissue and takes the tissue class most common around it (Healthy wood, Knot or Rot);
   one surrounded mostly by bark lies on the bark side of the gap under lifting bark and stays Background (Bark exists
   only inside the bark layer). The clear air under lifting bark stays Background (the partial-volume rims of that
   gap are material, as the crack work found).
4. Round 5 (2026-11-14, DUB_40 #81 "inside the wood surrounded there should never be background"): each piece of the
   clear air left in a pocket is a defect (`_pockets`): Rot in rot, Crack touching a crack or long and thin in the
   cross-section (POCKET_ELONG, POCKET_WIDTH_MM), else Insect; a gap running along the surface stays Background.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.pipeline import slice_of

BACKGROUND, WOOD, KNOT, ROT, BARK, CRACK, INSECT = 0, 1, 2, 3, 4, 5, 6
NAMES = {"background": BACKGROUND, "wood": WOOD, "knot": KNOT, "rot": ROT, "bark": BARK, "crack": CRACK,
         "insect": INSECT}
S26 = np.ones((3, 3, 3), bool)
SURFACE_SHARE = 0.2
INSECT_SHARE = 0.01
INSECT_MIN = 5
ROT_IN_KNOT = 0.1
KNOT_ROT_ENCLOSED = 0.7
ENCLOSED = 0.5
HOLLOW_MM = 3.0
CRACK_SHARE = 0.05
DECAY_CLOSE_MM = 3.0
BIG_MM3 = 1000.0
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "voids.json"   # with the code
SPECK_NEIGHBOURS = 16
SHEET_MM = 8.0
SHEET_MID_SD_MM = 2.0
SHEET_THIN_SD_MM = 0.9          # a gap up to about 3 mm thick (sd = thickness / sqrt 12)
SHEET_RATIO = 3.0
SHAPE_MIN_VOX = 200
SPLIT_MIN = 30
CORE_DEEP = 0.25
CORE_MIN = 3
HOLE_MM3 = (1.0, 1000.0)
HOLE_INPLANE_MM = 6.0
HOLE_MIN_MM = 1.5
HOLE_ROUND = 2.5
HOLE_AIR_SHARE = 0.5
RADIAL_COS = 0.7071
WALLED_MAX_MM3 = 20000.0        # round 5: a closed pocket up to this; above it (DUB_4: 1,231 cm3) it is the outside
POCKET_ELONG = 4.0
POCKET_WIDTH_MM = 2.0
GALLERY_INPLANE_MM = 6.0
GALLERY_ALONG_MM = 30.0
GAP_DEPTH_SPREAD = 0.5
GAL_LEN_MM = 10.0               # round 6: a gallery's cross-section is at most this long
GAL_MIN_MM2 = 3.0               # and at least this large (the dry run on DUB_10: 1-2 mm2 specks)
GAL_MIN_MM3 = 10.0              # and a 3-D piece this large or touching insect (drawn galleries: 33 mm3 and more)
GAL_MIN_DEPTH_MM = 2.5          # and this deep (slits in the outer bark)
GAL_BARK_MAX = 0.5              # a crack piece with more bark than this around it is in the bark
GAL_CORE = 2                    # voxels of clear air in it
GAL_WOOD_MM = 2.0               # a hole within this of Healthy wood is at the cambium (pilot: 97 % of DUB_23's touch it)
GAL_DEPTH_MM = 20.0             # and within this of the surface
GAL_WIDTH_MM = 2.0              # a crack piece's cross-sections at least this wide (a cavity, not a crack)
GAL_ELONG = 4.0                 # and less elongated than this
PARAMS = {"surface_share": SURFACE_SHARE, "insect_share": INSECT_SHARE, "insect_min": INSECT_MIN, "rot_in_knot": ROT_IN_KNOT, "knot_rot_enclosed": KNOT_ROT_ENCLOSED,
          "enclosed": ENCLOSED, "hollow_mm": HOLLOW_MM, "crack_share": CRACK_SHARE, "decay_close_mm": DECAY_CLOSE_MM,
          "speck_neighbours": SPECK_NEIGHBOURS, "sheet_mm": SHEET_MM, "sheet_mid_sd_mm": SHEET_MID_SD_MM,
          "sheet_thin_sd_mm": SHEET_THIN_SD_MM, "sheet_ratio": SHEET_RATIO, "hole_mm3": HOLE_MM3,
          "hole_inplane_mm": HOLE_INPLANE_MM, "hole_min_mm": HOLE_MIN_MM, "hole_round": HOLE_ROUND, "hole_air_share": HOLE_AIR_SHARE,
          "radial_cos": RADIAL_COS, "split_min": SPLIT_MIN, "core_deep": CORE_DEEP, "core_min": CORE_MIN,
          "walled_max_mm3": WALLED_MAX_MM3, "pocket_elong": POCKET_ELONG, "pocket_width_mm": POCKET_WIDTH_MM,
          "gallery_inplane_mm": GALLERY_INPLANE_MM, "gallery_along_mm": GALLERY_ALONG_MM,
          "gap_depth_spread": GAP_DEPTH_SPREAD, "gal_len_mm": GAL_LEN_MM, "gal_min_mm2": GAL_MIN_MM2,
          "gal_core": GAL_CORE, "gal_min_mm3": GAL_MIN_MM3, "gal_min_depth_mm": GAL_MIN_DEPTH_MM, "gal_bark_max": GAL_BARK_MAX, "gal_wood_mm": GAL_WOOD_MM, "gal_depth_mm": GAL_DEPTH_MM, "gal_width_mm": GAL_WIDTH_MM,
          "gal_elong": GAL_ELONG}
KINDS = ("outside", "under_bark", "near_surface", "sheet", "insect", "rot", "hollow_knot", "knot", "crack", "walled",
         "hole", "pocket", "pocket_insect", "pocket_crack", "pocket_gap", "pocket_open", "gallery")


def classify(shell: Dict[int, int], outside: int, thick_mm: float, sheet: bool = False, mm3: Optional[float] = None,
             elong: float = 1.0, width_mm: float = 0.0, under_bark_gallery: bool = False) -> Tuple[str, int]:
    """(kind, label) for an air component from its shell counts per label, its shell voxels outside the log, its
    thickness in mm and whether it is a sheet. 'outside', 'under_bark' and 'walled' keep Background.

    Round 5 (2026-11-14): a closed component with sound walls of at most WALLED_MAX_MM3 (*mm3*; None: not known, it
    stays walled) is a pocket in the wood: Crack when it touches a crack or is long and thin in the cross-section
    (*elong* at least POCKET_ELONG, *width_mm* at most POCKET_WIDTH_MM), else Insect. A gap under the bark that is a
    short gallery at the cambium (*under_bark_gallery*) is Insect."""
    tot = max(sum(shell.values()) + outside, 1)
    f = {k: shell.get(k, 0) / tot for k in (WOOD, KNOT, ROT, BARK, CRACK, INSECT)}
    if outside / tot >= SURFACE_SHARE:
        return "outside", BACKGROUND
    if f[BARK] >= SURFACE_SHARE:
        return ("gallery", INSECT) if under_bark_gallery and not sheet else ("under_bark", BACKGROUND)
    if sheet:
        return "sheet", CRACK
    if f[INSECT] >= INSECT_SHARE and shell.get(INSECT, 0) >= INSECT_MIN and f[INSECT] >= f[CRACK]:
        return "insect", INSECT
    if f[ROT] >= ENCLOSED or (f[ROT] >= ROT_IN_KNOT and f[ROT] + f[KNOT] >= KNOT_ROT_ENCLOSED):
        return "rot", ROT
    if f[KNOT] >= ENCLOSED:
        return ("hollow_knot", ROT) if thick_mm >= HOLLOW_MM else ("knot", KNOT)
    if f[CRACK] >= CRACK_SHARE:
        return "crack", CRACK
    if mm3 is not None and mm3 <= WALLED_MAX_MM3:
        if shell.get(CRACK, 0) or (elong >= POCKET_ELONG and width_mm <= POCKET_WIDTH_MM):
            return "pocket_crack", CRACK
        return "pocket_insect", INSECT
    return "walled", BACKGROUND


def inplane_shape(lab: np.ndarray, i: int, o: Tuple[slice, ...], zooms: Sequence[float], axis: int = 2
                  ) -> Tuple[float, float]:
    """(elongation, width in mm) of component *i* on its largest cross-section: the ratio of the spreads along its two
    principal axes there, and its width across (sqrt 12 times the smaller spread). 1 and 0 for a speck."""
    comp = np.moveaxis(lab[o] == i, axis, 0)
    k = int(np.argmax(comp.reshape(comp.shape[0], -1).sum(1)))
    sp = np.array([z for j, z in enumerate(zooms) if j != axis], np.float64)
    q = np.argwhere(comp[k]).astype(np.float64) * sp
    if len(q) < 3:
        return 1.0, 0.0
    sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(q.T)), 0.0))
    return float(sd[1] / max(sd[0], 1e-3)), float(np.sqrt(12.0) * sd[0])


def neighbourhood(ct: np.ndarray, idx: Tuple[np.ndarray, ...], thr: float) -> Tuple[np.ndarray, np.ndarray]:
    """For each voxel in *idx* (np.nonzero form): how many of its 26 neighbours are above *thr*, and the mean CT over
    its 3x3x3 neighbourhood (clipped at the volume edge)."""
    acc = np.zeros(len(idx[0]), np.float64)
    n = np.zeros(len(idx[0]), np.int16)
    hi = [s - 1 for s in ct.shape]
    for off in product((-1, 0, 1), repeat=3):
        v = ct[tuple(np.clip(i + o, 0, h) for i, o, h in zip(idx, off, hi))]
        acc += v
        if off != (0, 0, 0):
            n += v > thr
    return n, acc / 27.0


def majority_tissue(labels: np.ndarray, idx: Tuple[np.ndarray, ...]) -> np.ndarray:
    """For each voxel in *idx*, the tissue class most common among its 26 neighbours (Healthy wood, Knot, Rot or Bark;
    Healthy wood on a tie or with none): a speck at the bark/wood edge goes to the side it sits in (DUB_16: 22 % of
    its speckle is surrounded by bark)."""
    classes = (WOOD, KNOT, ROT, BARK)
    counts = np.zeros((len(classes), len(idx[0])), np.int16)
    hi = [s - 1 for s in labels.shape]
    for off in product((-1, 0, 1), repeat=3):
        if off == (0, 0, 0):
            continue
        v = labels[tuple(np.clip(i + o, 0, h) for i, o, h in zip(idx, off, hi))]
        for k, c in enumerate(classes):
            counts[k] += v == c
    best = np.argmax(counts, axis=0)                 # ties go to the first, Healthy wood
    return np.asarray(classes, np.uint8)[best]


def air_level(ct: np.ndarray, inside: np.ndarray, max_samples: int = 1_000_000) -> float:
    """The CT of air: 5th percentile outside the log (on a sample)."""
    flat = np.asarray(ct)[~np.asarray(inside, bool)]
    if flat.size == 0:
        return float(np.min(ct))
    return float(np.percentile(flat[:: flat.size // max_samples + 1], 5))


def is_sheet(lab: np.ndarray, i: int, o: Tuple[slice, ...], zooms: Sequence[float]) -> bool:
    """Whether component *i* is a sheet: spread (sd, mm) along its middle principal axis at least SHEET_MID_SD_MM and
    along its thinnest at most SHEET_THIN_SD_MM, and the first at least SHEET_RATIO times the second."""
    pts = np.argwhere(lab[o] == i).astype(np.float64)
    if len(pts) < 4:
        return False
    if len(pts) > 50_000:
        pts = pts[:: len(pts) // 50_000 + 1]
    pts *= np.asarray(zooms, np.float64)
    w = np.linalg.eigvalsh(np.cov((pts - pts.mean(axis=0)).T))
    sd = np.sqrt(np.maximum(w, 0.0))            # ascending: thinnest first
    return bool(sd[1] >= SHEET_MID_SD_MM and sd[0] <= SHEET_THIN_SD_MM and sd[1] >= SHEET_RATIO * sd[0])


def depth_mm(inside: np.ndarray, lab: np.ndarray, i: int, o: Tuple[slice, ...], zooms: Sequence[float],
             axis: int = 2) -> float:
    """Median depth (mm, in-plane) of component *i* below the log's surface, from per-slice distance maps of
    *inside* over the component's box padded by more than SHEET_MM; depths beyond the pad read as the pad."""
    d = depths_mm(inside, lab, i, o, zooms, axis)
    return float(np.median(d)) if d.size else float("inf")


def depths_mm(inside: np.ndarray, lab: np.ndarray, i: int, o: Tuple[slice, ...], zooms: Sequence[float],
              axis: int = 2) -> np.ndarray:
    """The depth (mm, in-plane) of each voxel of component *i* below the log's surface (`depth_mm`)."""
    sp = [z for k, z in enumerate(zooms) if k != axis]
    pad = [int(np.ceil((SHEET_MM + 2) / z)) for z in zooms]
    pad[axis] = 0
    oo = tuple(slice(max(s.start - q, 0), min(s.stop + q, dim)) for s, q, dim in zip(o, pad, inside.shape))
    comp = lab[oo] == i
    ins = np.asarray(inside[oo], bool)
    d = []
    for z in range(comp.shape[axis]):
        sel = [slice(None)] * 3
        sel[axis] = z
        c = comp[tuple(sel)]
        if not c.any():
            continue
        m = ins[tuple(sel)]
        e = ndi.distance_transform_edt(np.pad(m, 1, constant_values=True), sampling=sp)[1:-1, 1:-1] \
            if not m.all() else np.full(m.shape, np.inf)
        d.append(e[c])
    return np.concatenate(d) if d else np.zeros(0)


def along_surface(inside: np.ndarray, lab: np.ndarray, i: int, o: Tuple[slice, ...], zooms: Sequence[float],
                  axis: int = 2) -> bool:
    """Whether component *i* runs along the log's surface: its sheet normal (least-variance direction) within 45
    degrees of the radius from the log's centre (on the component's middle slice) to the component's centroid."""
    pts = np.argwhere(lab[o] == i).astype(np.float64) + [s.start for s in o]
    if len(pts) < 4:
        return True
    if len(pts) > 50_000:
        pts = pts[:: len(pts) // 50_000 + 1]
    mm = pts * np.asarray(zooms, np.float64)
    w, v = np.linalg.eigh(np.cov((mm - mm.mean(axis=0)).T) + 1e-9 * np.eye(3))
    normal = v[:, 0]
    zmid = int(round(pts[:, axis].mean()))
    sel = [slice(None)] * 3
    sel[axis] = zmid
    ins = np.asarray(inside[tuple(sel)], bool)
    if not ins.any():
        return True
    inpl = [k for k in range(3) if k != axis]
    centre = np.array(ndi.center_of_mass(ins)) * np.array([zooms[k] for k in inpl])
    radial = np.zeros(3)
    radial[inpl] = mm[:, inpl].mean(axis=0) - centre
    n = np.linalg.norm(radial)
    return True if n < 1e-6 else bool(abs(float(normal @ radial)) / n >= RADIAL_COS)


def _ball(radius_mm: float, zooms: Sequence[float]) -> np.ndarray:
    r = [max(int(radius_mm / z), 1) for z in zooms]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    return sum((gi * z / radius_mm) ** 2 for gi, z in zip(g, zooms)) <= 1.0


def _component_at(lab: np.ndarray, p: Tuple[int, ...], reach: int = 3) -> int:
    """The component at voxel *p*, or the largest one within *reach* voxels of it; 0 if none."""
    o = tuple(slice(max(a - reach, 0), min(a + reach + 1, s)) for a, s in zip(p, lab.shape))
    if all(0 <= a < s for a, s in zip(p, lab.shape)) and lab[p]:
        return int(lab[p])
    ids = lab[o][lab[o] > 0]
    return int(np.bincount(ids).argmax()) if ids.size else 0


def _split_walled(lab: np.ndarray, objs, sizes: np.ndarray, walled: np.ndarray, ct: np.ndarray, air: float, thr: float
                  ) -> List[Tuple[Tuple[slice, ...], np.ndarray]]:
    """Step 1b (module doc) for the walled components of at least SPLIT_MIN voxels: [(bbox, mask)] of the voxels that
    are tissue, those not next to a core of at least CORE_MIN voxels of nearly pure air (below air + CORE_DEEP of the
    way to the air threshold: noise in the dried band does not get there)."""
    deep = air + CORE_DEEP * (thr - air)
    tissue = []
    for i in np.flatnonzero(walled[1:] & (sizes[1:] >= SPLIT_MIN)) + 1:
        o = objs[i - 1]
        if o is None:
            continue
        comp = lab[o] == i
        cl, k = ndi.label(comp & (np.asarray(ct[o], np.float32) <= deep), S26)
        cs = np.bincount(cl.ravel(), minlength=k + 1)
        cs[0] = 0
        zone = ndi.binary_dilation(cs[cl] >= CORE_MIN, S26) & comp
        tissue.append((o, comp & ~zone))
    return tissue


def load_rulings(path) -> Dict[str, List[dict]]:
    """{case: [ruling]} from a rulings file (configs/rulings/voids.json); {} if it does not exist."""
    import json

    p = Path(path)
    return json.loads(p.read_text()).get("rulings", {}) if p.exists() else {}


def apply(labels: np.ndarray, ct: np.ndarray, inside: np.ndarray, zooms: Sequence[float], thr: float,
          layer: Optional[np.ndarray] = None, rulings: Sequence[dict] = (), axis: int = 2,
          pockets: Optional[np.ndarray] = None, gallery_crack: Optional[np.ndarray] = None,
          gallery_wood_mm: float = GAL_WOOD_MM, seen_wood: Optional[np.ndarray] = None
          ) -> Tuple[np.ndarray, Dict[str, object]]:
    """The labels with the air inside the log assigned (module doc); per kind the voxels it covered, the speckle
    voxels, the rulings applied, and every component of at least BIG_MM3 (point, mm3, kind) for review.

    *pockets*: a boolean volume set True, in place, on the voxels step 4 gave a class (the background step keeps
    them out of the insect growth of `reconcile.grow`). *gallery_wood_mm*: step 5's reach from the wood (GAL_WOOD_MM,
    plus the log's inner-bark offset where a ruling moves the bark line deeper). *seen_wood*: set True, in place, on
    the voxels step 6 made Insect (the author saw them as Healthy wood: `pins.apply(seen_wood=...)`).

    *layer* is accepted for the background step's call and not used: the bark layer marks every air voxel outside,
    deep cavities included, so it cannot tell the gap under the bark from a gallery (checked 2026-10-18)."""
    zooms = tuple(float(z) for z in zooms)
    vox = float(np.prod(zooms))
    inside = np.asarray(inside, bool)
    out = np.array(labels, np.uint8, copy=True)
    stats: Dict[str, object] = {k: 0 for k in KINDS}
    stats.update(speckle_to_wood=0, speckle_bark_side_kept=0, speckle_to_other=0, components=0, big=[], rulings=[])

    # 1. components of the air inside the log
    lab, n = ndi.label(inside & (out == BACKGROUND), S26)
    stats["components"] = int(n)
    if not n:                                   # no air: only the crack pieces of step 5, and step 6
        stats.update(galleries(out, ct, inside, zooms, (air_level(ct, inside) + thr) / 2.0, axis, pockets,
                               gallery_crack, wood_mm=gallery_wood_mm))
        stats.update(wood_air(out, ct, inside, zooms, thr, axis, wood_mm=gallery_wood_mm, mark=seen_wood))
        return out, stats
    grown = ndi.grey_dilation(lab, footprint=S26)
    shell = (grown > 0) & (lab == 0)
    counts = {k: np.bincount(grown[shell & (out == k)], minlength=n + 1) for k in (WOOD, KNOT, ROT, BARK, CRACK, INSECT)}
    # round 5 (the review): the ignored scan ends (label 7) and the first and last slice (a gold part is a crop along
    # the log) are not walls: air running into them is not known to be closed
    outside = np.bincount(grown[shell & ~inside], minlength=n + 1)
    open_end = np.bincount(grown[shell & (out == 7)], minlength=n + 1) > 0
    for z in (0, out.shape[axis] - 1):
        open_end |= np.bincount(np.asarray(slice_of(lab, axis, z)).ravel(), minlength=n + 1) > 0
    del grown, shell
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    objs = ndi.find_objects(lab)
    new = np.zeros(n + 1, np.uint8)
    walled = np.zeros(n + 1, bool)
    holes = np.zeros(n + 1, bool)
    pocket = np.zeros(n + 1, bool)               # closed, sound walls, at most WALLED_MAX_MM3: step 4
    big_pockets = []
    clear = (air_level(ct, inside) + thr) / 2.0          # clear air: below the midpoint of air and the air threshold
    for i in range(1, n + 1):
        thick = 0.0
        if counts[KNOT][i] and objs[i - 1] is not None:
            comp = np.pad(lab[objs[i - 1]] == i, 1)
            thick = 2 * float(ndi.distance_transform_edt(comp, sampling=zooms).max())
        sheet = bool(sizes[i] >= SHAPE_MIN_VOX and is_sheet(lab, i, objs[i - 1], zooms))
        o = objs[i - 1]
        mm3 = float(sizes[i]) * vox
        ext = sorted((o[k].stop - o[k].start) * zooms[k] for k in range(3) if k != axis)
        gallery = ext[1] <= GALLERY_INPLANE_MM and (o[axis].stop - o[axis].start) * zooms[axis] <= GALLERY_ALONG_MM \
            and mm3 >= HOLE_MM3[0] and float((np.asarray(ct[o])[lab[o] == i] <= clear).mean()) >= HOLE_AIR_SHARE
        kind, to = classify({k: int(counts[k][i]) for k in counts}, int(outside[i]), thick, sheet,
                            None if open_end[i] else mm3, under_bark_gallery=gallery)
        if kind in ("pocket_insect", "pocket_crack"):
            kind, to = "pocket", BACKGROUND           # its air is judged once the dim tissue in it is tissue (step 4)
        if kind in ("crack", "sheet") and depth_mm(inside, lab, i, objs[i - 1], zooms) <= SHEET_MM \
                and along_surface(inside, lab, i, objs[i - 1], zooms, axis):
            kind, to = "near_surface", BACKGROUND
        if kind in ("walled", "under_bark", "pocket", "gallery") and not sheet \
                and HOLE_MM3[0] <= sizes[i] * vox <= HOLE_MM3[1]:
            o = objs[i - 1]
            inpl = [k for k in range(3) if k != axis]
            ext = sorted((o[k].stop - o[k].start) * zooms[k] for k in inpl)
            if ext[1] <= HOLE_INPLANE_MM and ext[0] >= HOLE_MIN_MM and ext[1] <= HOLE_ROUND * ext[0] \
                    and float((np.asarray(ct[o])[lab[o] == i] <= clear).mean()) >= HOLE_AIR_SHARE:
                kind, to = "hole", INSECT
        new[i] = to
        pocket[i] = kind == "pocket"
        walled[i] = kind in ("walled", "under_bark", "pocket")
        holes[i] = kind == "hole"
        stats[kind] += int(sizes[i])
        if sizes[i] * vox >= BIG_MM3:
            o = objs[i - 1]
            pts = np.argwhere(lab[o] == i)
            p = pts[len(pts) // 2] + [s.start for s in o]
            stats["big"].append({"point": [int(x) for x in p], "mm3": round(float(sizes[i]) * vox, 1), "kind": kind,
                                 "to": int(to), "bbox": [[s.start, s.stop] for s in o]})
            if kind == "pocket":                       # step 4 decides its class: filled in below
                big_pockets.append((stats["big"][-1], tuple(a + s.start for a, s in zip(np.nonzero(lab[o] == i), o))))

    # 2. rulings: the component holding each point gets the ruling's class instead of the rule's
    ruled = []
    for r in rulings:
        p = tuple(int(x) for x in r["point"])
        i = _component_at(lab, p)
        if i:
            new[i] = 0
            walled[i] = False
            pocket[i] = False
        ruled.append((r, p, i))
    # 1b. walled air that is dim tissue around a few pockets of air (module doc): the tissue away from the pockets
    dim_tissue = _split_walled(lab, objs, sizes, walled, ct, air_level(ct, inside), thr)
    stats["split_tissue"] = int(sum(int(m.sum()) for _, m in dim_tissue))
    changed = new[lab]
    m = changed > 0
    out[m] = changed[m]
    # a hole's partial-volume rim (one voxel in the cross-section) is the hole too; not the air of a gallery
    holes &= ~np.isin(np.arange(n + 1), [i for _, _, i in ruled])
    if holes.any():
        inplane = np.ones((3, 3, 3), bool)
        for k, sl in ((0, slice(0, 1)), (2, slice(2, 3))):
            idx = [slice(None)] * 3
            idx[axis] = sl
            inplane[tuple(idx)] = False
        rim = ndi.binary_dilation(holes[lab], inplane) & np.isin(out, (WOOD, BARK)) & inside
        out[rim] = INSECT
        stats["hole_rim"] = int(rim.sum())
        del rim
    # the dim tissue takes the tissue class around it (a speck surrounded by bark is bark here: dim bark, not the gap)
    for o, m in dim_tissue:
        sub = out[o]
        sel = np.nonzero(m & (sub == BACKGROUND))
        if sel[0].size:
            glob = tuple(a + s.start for a, s in zip(sel, o))
            sub[sel] = majority_tissue(out, glob)
    del changed, m
    for r, p, i in ruled:
        rec = {"point": list(p), "to": r["to"], "region": r.get("region", "air"), "component": i, "voxels": 0}
        if i:
            to = NAMES[r["to"]]
            o = objs[i - 1]
            if r.get("region") == "decayed":
                ball = _ball(DECAY_CLOSE_MM, zooms)
                pad = [max(int(k), 1) for k in np.array(ball.shape) // 2]
                oo = tuple(slice(max(s.start - q, 0), min(s.stop + q, dim)) for s, q, dim in zip(o, pad, out.shape))
                comp = np.pad(lab[oo] == i, [(q, q) for q in pad])
                closed = ndi.binary_fill_holes(ndi.binary_closing(comp, ball))
                closed = closed[tuple(slice(q, -q) for q in pad)] & inside[oo]
                m = closed & np.isin(out[oo], (WOOD, CRACK, BACKGROUND))
            else:
                oo = o
                m = lab[oo] == i
            out[oo][m] = to
            rec["voxels"] = int(m.sum())
        stats["rulings"].append(rec)
    # 3. speckle in voids with sound walls and gaps under the bark: tissue at partial volume, not air
    idx = np.nonzero(walled[lab] & (out == BACKGROUND))
    if len(idx[0]):
        n_mat, mean = neighbourhood(ct, idx, thr)
        air = air_level(ct, inside)
        own = np.asarray(ct)[idx]
        tissue = (n_mat >= SPECK_NEIGHBOURS) & (mean > thr) & (own > (air + thr) / 2.0)
        sel = tuple(i[tissue] for i in idx)
        to = majority_tissue(out, sel)
        # Bark exists only inside the bark layer (the user-approved line, which marks this air outside): a speck on
        # the bark side of the gap under lifting bark stays Background, as the gap does
        keep = to != BARK
        out[tuple(i[keep] for i in sel)] = to[keep]
        stats["speckle_to_wood"] = int((to == WOOD).sum())
        stats["speckle_bark_side_kept"] = int((to == BARK).sum())
        stats["speckle_to_other"] = int(((to != WOOD) & (to != BARK)).sum())
    # 4. round 5: the air left in a closed pocket is a defect
    rem = pocket[lab] & (out == BACKGROUND) if pocket.any() else None
    del lab
    if rem is not None:
        _pockets(out, inside, rem, zooms, axis, stats, pockets)
    for rec, v in big_pockets:                   # the class most of the pocket took (its dim tissue included)
        rec["to"] = int(np.bincount(out[v], minlength=8).argmax())
    # 5. round 6: galleries cut across
    stats.update(galleries(out, ct, inside, zooms, clear, axis, pockets, gallery_crack, wood_mm=gallery_wood_mm))
    # 6. round 10: the same tests for air the models called Healthy wood
    stats.update(wood_air(out, ct, inside, zooms, thr, axis, wood_mm=gallery_wood_mm, mark=seen_wood))
    return out, stats


def wood_air(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, zooms: Sequence[float], thr: float, axis: int = 2,
             wood_mm: float = GAL_WOOD_MM, mark: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Step 6 (round 10, 2026-12-02), in place: closed air that the models called Healthy wood, judged by the tests of
    steps 1 and 5 as if it were Background. Steps 1-5 see only Background, and the background step makes air labelled
    wood Background only when it is a cavity over CAVITY_MM thick, so the models' misses stayed wood: the review of the
    release of 2026-12-01 found round holes and oval galleries at the cambium on DUB_14/17/18/22/23/36 (about 30 of
    the 73 closed pieces of 10 mm3 and more, the rest speckle of the dried band and slivers of the gap under the bark).

    The air is the voxels below the air threshold labelled wood, in 26-connected pieces walled by tissue (wood, knot,
    bark, but less than ISLAND_BARK bark: holes in the bark are `background.wood_in_bark`'s) or insect only: not touching Background, label 7, anything outside the log or either end slice (the gap under
    the bark and the furrows are open to the Background around them), nor crack or rot (air beside a crack is the
    crack's, steps 1-2's rules; air at the edge of rot is the rot rules', `rot_zone`). A piece that passes step 1's small closed hole test (HOLE_*) is Insect with its
    partial-volume rim in the cross-section; on the others step 5's cut-across test (`galleries`) runs as if they were
    Background, and what it makes Insect is Insect. Speckle fails both: it is not at least HOLE_AIR_SHARE clear air,
    and its pieces are smaller than GAL_MIN_MM2 in a cross-section or than GAL_MIN_MM3 along the log. New insect that
    would join a crack, directly or through the insect it touches, keeps its label (the code says why). *mark* gets the
    new insect (the pins read it as the Healthy wood the author saw, `pins.apply(seen_wood=...)`)."""
    zooms = tuple(float(z) for z in zooms)
    vox = float(np.prod(zooms))
    st = {"wood_hole": 0, "wood_hole_rim": 0, "wood_gallery": 0, "wood_by_crack": 0}
    inside = np.asarray(inside, bool)
    W = inside & (np.asarray(ct) < thr) & (out == WOOD)
    cc, n = ndi.label(W, S26)
    if not n:
        return st
    grown = ndi.grey_dilation(cc, footprint=S26)
    shell = (grown > 0) & (cc == 0)
    bad = np.zeros(n + 1, bool)
    bad[np.unique(grown[shell & (~inside | np.isin(out, (BACKGROUND, ROT, CRACK, 7)))])] = True
    # air walled mostly by bark is the bark's (`background.wood_in_bark` makes such islands Bark after this step: the
    # holes in DUB_23's bark were Bark in the release of 2026-12-01 and step 6 had made them insect)
    from wood_seg.annotation.background import ISLAND_BARK

    tot = np.bincount(grown[shell], minlength=n + 1)
    brk = np.bincount(grown[shell & (out == BARK)], minlength=n + 1)
    bad |= brk >= ISLAND_BARK * np.maximum(tot, 1)
    del grown, shell, tot, brk
    for z in (0, out.shape[axis] - 1):
        bad[np.unique(np.asarray(slice_of(cc, axis, z)))] = True
    bad[0] = True
    clear = (air_level(ct, inside) + thr) / 2.0
    sizes = np.bincount(cc.ravel(), minlength=n + 1)
    objs = ndi.find_objects(cc)
    inpl = [k for k in range(3) if k != axis]
    hole = np.zeros(n + 1, bool)
    for i in np.flatnonzero(~bad):
        o = objs[i - 1]
        if o is None or not (HOLE_MM3[0] <= sizes[i] * vox <= HOLE_MM3[1]):
            continue
        ext = sorted((o[k].stop - o[k].start) * zooms[k] for k in inpl)
        if ext[1] <= HOLE_INPLANE_MM and ext[0] >= HOLE_MIN_MM and ext[1] <= HOLE_ROUND * ext[0] \
                and float((np.asarray(ct[o])[cc[o] == i] <= clear).mean()) >= HOLE_AIR_SHARE \
                and not (sizes[i] >= SHAPE_MIN_VOX and is_sheet(cc, i, o, zooms)):
            hole[i] = True
    closed = ~bad
    closed[0] = False
    C = closed[cc]
    if not C.any():
        return st
    H = hole[cc]
    tmp = np.array(out, copy=True)
    tmp[C & ~H] = BACKGROUND
    galleries(tmp, ct, inside, zooms, clear, axis, wood_mm=wood_mm)
    G = (tmp == INSECT) & C & ~H
    del tmp, cc
    rim = np.zeros(out.shape, bool)
    if H.any():
        inplane = np.ones((3, 3, 3), bool)
        for k, sl in ((0, slice(0, 1)), (2, slice(2, 3))):
            idx = [slice(None)] * 3
            idx[axis] = sl
            inplane[tuple(idx)] = False
        rim = ndi.binary_dilation(H, inplane) & np.isin(out, (WOOD, BARK)) & inside & ~H
    new = H | G | rim
    if new.any() and (out == CRACK).any():
        # new insect that would join a crack, directly or through the insect it touches, keeps its label: the joined
        # object's class is decided by its length along the log (reconcile.unify_insect_crack), and a gallery the
        # models split with wood gaps became Crack as one 18 mm object (DUB_17 z424-458, DUB_18 z377-419: the review
        # of the round-10 run, 2026-12-02)
        lab, k = ndi.label(new | (out == INSECT) | (out == CRACK), S26)
        joins = np.bincount(lab[out == CRACK], minlength=k + 1) > 0
        joins[0] = False
        drop = new & joins[lab]
        del lab
        st["wood_by_crack"] = int(drop.sum())
        H &= ~drop
        G &= ~drop
        rim &= ~drop
        new &= ~drop
    out[new] = INSECT
    if mark is not None:
        mark |= new
    st.update(wood_hole=int(H.sum()), wood_hole_rim=int(rim.sum()), wood_gallery=int(G.sum()))
    return st


def _blob_shape(pts_mm: np.ndarray) -> Tuple[float, float]:
    """(length, width) in mm of a 2-D blob from its pixel centres: sqrt 12 times the spreads along its principal axes
    (exact for a filled rectangle), at least one pixel's worth."""
    if len(pts_mm) < 3:
        return float(np.ptp(pts_mm, axis=0).max()) if len(pts_mm) > 1 else 0.0, 0.0
    sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts_mm.T)), 0.0))
    return float(np.sqrt(12.0) * sd[1]), float(np.sqrt(12.0) * sd[0])


def galleries(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, zooms: Sequence[float], clear: float,
              axis: int = 2, mark: Optional[np.ndarray] = None, from_crack: Optional[np.ndarray] = None,
              wood_mm: float = GAL_WOOD_MM) -> Dict[str, int]:
    """Step 5 (round 6, 2026-11-17), in place: insect galleries cut across, from the user's 110 drawings on DUB_23
    (and DUB_24/25/28/34). Larvae feeding in the inner bark and the outer sapwood leave tunnels a few millimetres
    across that meander along the log; in a cross-section they are small enclosed holes. Two cases:

    - Background (step 1 calls them 'under the bark': on DUB_23 they join the gap under the bark and the air of the
      furrows into networks of hundreds of cm3, so no 3-D test sees them): per cross-section, a hole enclosed by the
      log (not touching the outside), at most GAL_LEN_MM long (the gap under lifting bark is longer around the log),
      at least GAL_MIN_MM2 large with GAL_CORE voxels of clear air, within GAL_WOOD_MM of Healthy wood (the cambium
      zone; air pockets in the outer bark are not), GAL_MIN_DEPTH_MM to GAL_DEPTH_MM under the surface -> Insect
      ("gallery_cut");
    - Crack: a 3-D crack piece within GAL_DEPTH_MM of the surface (median) whose cross-sections are cavities, not
      cracks (median over its slices: at most GAL_LEN_MM long, at least GAL_WIDTH_MM wide, less elongated than
      GAL_ELONG), not a sheet and not in the bark (at most GAL_BARK_MAX of its shell) -> Insect ("gallery_crack"): the
      models called the oval tunnels in the sapwood crack (DUB_23 #149 #153); a check is a long thin line in every
      cross-section.

    The dry run on the 31 logs of release 2026-11-14 (round6_galleries_dry.py, round6_gallery_samples.py): holes like
    the drawn ones on logs the user never marked (DUB_19), 6-64 cm3 more insect on the logs with galleries under the
    bark (DUB_14/16/17/18/22), specks and slits in the outer bark before GAL_MIN_MM2, GAL_MIN_DEPTH_MM, GAL_BARK_MAX.
    The pilot's samples (DUB_25/26): pockets inside bark plates 2-4 mm from the wood (air between plates is bark's);
    97 % of the area of DUB_23's holes touches the wood, so GAL_WOOD_MM is 2 mm.

    The holes cut across must make a 3-D piece of at least GAL_MIN_MM3 or touch insect: a gallery runs along the log,
    a hole that qualifies on a slice or two is a pore (the audit of release 2026-11-18: 8,109 insect pieces under 5 mm3;
    the drawn galleries of DUB_23 were 33 mm3 and more). *mark* (step 4's pockets) gets the Background voxels made Insect, so the pins read them as the user saw them;
    *from_crack* the Crack voxels made Insect (the pins read them as Crack, `pins.apply` gallery_crack).

    *wood_mm* (GAL_WOOD_MM by default): round 7, on a log whose bark line a ruling moves deeper by the inner bark
    (`bark.refine.read_deeper`), the cambium lies that much above the wood, so a hole within GAL_WOOD_MM plus the offset
    of the wood is at the cambium (DUB_19, 1.75 mm deeper: 11 cm3 of galleries went back to air without it)."""
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    px = sp[0] * sp[1]
    st = {"gallery_cut": 0, "gallery_crack": 0, "gallery_short": 0}
    s8 = np.ones((3, 3), bool)
    n = out.shape[axis]
    had_insect = out == INSECT
    cut = np.zeros(out.shape, bool)
    for z in range(n):
        I = np.asarray(slice_of(inside, axis, z), bool)
        L = slice_of(out, axis, z)
        m = I & (L == BACKGROUND)
        if not m.any():
            continue
        lab2, k = ndi.label(m, s8)
        bad = np.zeros(k + 1, bool)
        bad[np.unique(lab2[ndi.binary_dilation(~I, s8) & m])] = True
        C = np.asarray(slice_of(ct, axis, z), np.float32)
        dep = dw = None
        for i, o in enumerate(ndi.find_objects(lab2), 1):
            if o is None or bad[i]:
                continue
            b = lab2[o] == i
            nb = int(b.sum())
            if nb * px < GAL_MIN_MM2 or int((C[o][b] <= clear).sum()) < GAL_CORE:
                continue
            length, _ = _blob_shape((np.argwhere(b) + [s.start for s in o]) * sp)
            if length > GAL_LEN_MM:
                continue
            if dep is None:
                dep = ndi.distance_transform_edt(np.pad(I, 1), sampling=sp)[1:-1, 1:-1]
                dw = ndi.distance_transform_edt(L != WOOD, sampling=sp)
            if dep[o][b].min() > GAL_DEPTH_MM or float(np.median(dep[o][b])) < GAL_MIN_DEPTH_MM \
                    or dw[o][b].min() > wood_mm:
                continue
            L[o][b] = INSECT
            slice_of(cut, axis, z)[o][b] = True
            st["gallery_cut"] += nb
    # a gallery runs along the log: a piece cut on a slice or two only, smaller than GAL_MIN_MM3 and touching no insect,
    # is a pore (the audit of release 2026-11-18: 8,109 insect pieces under 5 mm3)
    if cut.any():
        cl3, k3 = ndi.label(cut, S26)
        vox = float(np.prod(zooms))
        sizes = np.bincount(cl3.ravel(), minlength=k3 + 1) * vox
        touch = np.zeros(k3 + 1, bool)
        # every piece next to insect (a grey dilation keeps only the highest label beside each insect voxel, so a
        # second piece touching the same voxel was dropped as a pore: the review of 2026-11-20)
        touch[np.unique(cl3[ndi.binary_dilation(had_insect, S26) & (cl3 > 0)])] = True
        short = (sizes < GAL_MIN_MM3) & ~touch
        short[0] = False
        drop = short[cl3]
        out[drop] = BACKGROUND
        cut &= ~drop
        st["gallery_short"] = int(drop.sum())
        st["gallery_cut"] -= int(drop.sum())
        del cl3, drop
        if mark is not None:
            mark |= cut
    del cut, had_insect
    # crack pieces whose cross-sections are cavities
    cl, k = ndi.label(np.asarray(inside, bool) & (out == CRACK), S26)
    for i, o in enumerate(ndi.find_objects(cl), 1):
        if o is None:
            continue
        c = cl[o] == i
        if int(c.sum()) < 4:
            continue
        w = np.argwhere(c)
        zz = w[:, axis]
        order = np.argsort(zz, kind="stable")
        w, zz = w[order], zz[order]
        inpl = [j for j in range(3) if j != axis]
        lens, wids = [], []
        for g in np.split(w, np.flatnonzero(np.diff(zz)) + 1):
            ln, wd = _blob_shape(g[:, inpl] * sp)
            lens.append(ln)
            wids.append(wd)
        ln, wd = float(np.median(lens)), float(np.median(wids))
        if ln > GAL_LEN_MM or wd < GAL_WIDTH_MM or ln >= GAL_ELONG * wd:
            continue
        if depth_mm(inside, cl, i, o, zooms, axis) > GAL_DEPTH_MM:
            continue
        if int(c.sum()) >= SHAPE_MIN_VOX and is_sheet(cl, i, o, zooms):
            continue
        oo = tuple(slice(max(q.start - 1, 0), min(q.stop + 1, dim)) for q, dim in zip(o, out.shape))
        cc = cl[oo] == i
        sh = out[oo][ndi.binary_dilation(cc, S26) & ~cc]
        if float((sh == BARK).mean()) > GAL_BARK_MAX:
            continue
        out[o][c] = INSECT
        if from_crack is not None:
            from_crack[o][c] = True
        st["gallery_crack"] += int(c.sum())
    return st


def _pockets(out: np.ndarray, inside: np.ndarray, rem: np.ndarray, zooms: Sequence[float], axis: int,
             stats: Dict[str, object], mark: Optional[np.ndarray] = None) -> None:
    """Step 4 (round 5, 2026-11-14), in place: each 26-connected piece of the air left in the closed pockets (*rem*)
    after steps 1b and 3 is classified again from its own shell (`classify` with its volume and in-plane shape): Rot
    in rot, Crack touching a crack or long and thin, else Insect. A piece wider than GALLERY_INPLANE_MM that lies
    within SHEET_MM of the surface and runs along it is a gap under a plate of bark or a shallow shake and stays
    Background ("pocket_gap": its depth under the surface varies by at most GAP_DEPTH_SPREAD of its width; the
    principal-axis test of `along_surface` misreads a short curved gap); so does one now open to the outside or to
    bark."""
    vox = float(np.prod(zooms))
    l2, n2 = ndi.label(rem, S26)
    for j, o in enumerate(ndi.find_objects(l2), 1):
        if o is None:
            continue
        oo = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, d)) for s, d in zip(o, out.shape))
        c = l2[oo] == j
        sh = ndi.binary_dilation(c, S26) & ~c
        L = out[oo][sh]
        I = np.asarray(inside[oo], bool)[sh] & (L != 7)
        shell = {k: int(((L == k) & I).sum()) for k in (WOOD, KNOT, ROT, BARK, CRACK, INSECT)}
        n_out = int((~I).sum())
        if o[axis].start == 0 or o[axis].stop == out.shape[axis] or (L == 7).any():
            stats["pocket_open"] = int(stats.get("pocket_open", 0)) + int(c.sum())   # not known to be closed
            continue
        thick = 2 * float(ndi.distance_transform_edt(np.pad(c, 1), sampling=zooms).max()) if shell[KNOT] else 0.0
        elong, width = inplane_shape(l2, j, o, zooms, axis)
        kind, to = classify(shell, n_out, thick, False, float(c.sum()) * vox, elong, width)
        ext = max((o[k].stop - o[k].start) * zooms[k] for k in range(3) if k != axis)
        if to and to != ROT and ext > GALLERY_INPLANE_MM:
            d = depths_mm(inside, l2, j, o, zooms, axis)
            if d.size and np.median(d) <= SHEET_MM and np.ptp(d) <= GAP_DEPTH_SPREAD * ext:
                kind, to = "pocket_gap", BACKGROUND    # it runs along the surface at about one depth
        if to:
            out[oo][c] = to
            if mark is not None:
                mark[oo][c] = True
        key = kind if kind.startswith("pocket") else f"pocket_{kind}"
        stats[key] = int(stats.get(key, 0)) + int(c.sum())
