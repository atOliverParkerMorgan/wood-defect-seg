"""Knots as objects: split the Knot label into single knots and measure them (docs/NEXT_PHASE.md, 2.1).

Plain connected components merge knots where they meet at the pith (DUB_10's largest "knot" ran 249 mm along the log
from the pith). Here the knot voxels farther than CORE_MM from the pith line are split into connected components; each
is one knot; the core voxels then go to the nearest knot within CORE_JOIN_MM. Each knot is measured in the log's own
cylindrical frame (r from the pith, azimuth, z along the log), the quantities wood science and the grading standards
use (EN 1316-1: the knot's short axis; Johansson et al. 2013; Longuetaud et al. 2012):

  azimuth_deg, z_insert_mm (where the knot leaves the pith zone), inclination_deg (rise along the log per radial mm),
  r_in_mm / r_out_mm / length_mm (radial extent), d_max_mm and d_out_mm (equivalent diameter of the knot's cross-
  section across its axis, the largest and the outermost), minor_mm (short axis of the largest cross-section;
  below 10 mm the axis of a short knot is ill-defined against BIN_MM and minor_mm exceeds d_max_mm on 38 % of
  knots, against 5 % from 10 mm: read it only for knots of 10 mm and more),
  reaches_surface (within SURFACE_MM of the bark or the outside), rot_share (share of the knot's rim that is Rot: a
  candidate dead or decayed knot), volume_cm3.

`match` compares two knot tables (a model's and the labels'): detection by overlap, and the errors of the matched
knots' measurements.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

KNOT, ROT, BARK = 2, 3, 4
CORE_MM = 20.0           # knots merge inside this radius round the pith
CORE_JOIN_MM = 25.0      # a core voxel joins the knot it connects to within this path length
MIN_MM3 = 50.0           # smaller pieces are not knots (specks)
BIN_MM = 5.0             # radial bins for the diameter profile
SURFACE_MM = 5.0
S26 = np.ones((3, 3, 3), bool)


def _frame(shape: Sequence[int], axis: int, pith: np.ndarray, zooms: Sequence[float], idx: np.ndarray
           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """r (mm from the pith), azimuth (rad), z (mm along the log) of voxel indices idx (n, 3)."""
    other = [k for k in range(3) if k != axis]
    z = idx[:, axis]
    pa, pb = pith[z, 0], pith[z, 1]
    da = (idx[:, other[0]] - pa) * zooms[other[0]]
    db = (idx[:, other[1]] - pb) * zooms[other[1]]
    return np.hypot(da, db), np.arctan2(da, db), z * float(zooms[axis])


def instances(labels: np.ndarray, pith: np.ndarray, zooms: Sequence[float], axis: int
              ) -> Tuple[np.ndarray, int]:
    """An instance volume (int32, 0 = no knot) and the number of knots."""
    knot = labels == KNOT
    lab = np.zeros(labels.shape, np.int32)
    if not knot.any():
        return lab, 0
    idx = np.argwhere(knot)
    r, _, _ = _frame(labels.shape, axis, pith, zooms, idx)
    r = np.nan_to_num(r, nan=1e9)
    outer = np.zeros(labels.shape, bool)
    outer[tuple(idx[r >= CORE_MM].T)] = True
    cc, n = ndi.label(outer, S26)
    vox = float(np.prod(zooms))
    size = np.bincount(cc.ravel(), minlength=n + 1) * vox
    keep = size >= MIN_MM3
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    lab = remap[cc]
    core = knot & (lab == 0) & ~outer
    if core.any() and keep.any():
        # the core voxels take the knot they connect to through knot voxels (a geodesic grow, one voxel per step), on
        # the box round the core only
        box = tuple(slice(max(int(v.min()) - 2, 0), int(v.max()) + 3) for v in np.nonzero(core))
        L, C = lab[box], core[box]
        steps = int(np.ceil(CORE_JOIN_MM / min(zooms))) + 1
        for _ in range(steps):
            free = C & (L == 0)
            if not free.any():
                break
            grown = ndi.grey_dilation(L, footprint=S26)
            new = free & (grown > 0)
            if not new.any():
                break
            L[new] = grown[new]
        lab[box] = L
    return lab, int(keep.sum())


OUTLINE_CLOSE_MM = 8.0   # open cracks narrower than about twice this stay inside the log's outline


def depth_below_bark(labels: np.ndarray, zooms: Sequence[float], axis: Optional[int] = None) -> np.ndarray:
    """mm from each voxel to the outside of the log: the bark, or background outside the log's outline. With *axis*,
    the outline is each cross-section closed over OUTLINE_CLOSE_MM and filled, so a wide open crack running in from
    the surface (labelled Background) is not "outside" (DUB_18, 2026-11-29: knot pieces beside one were called
    edge pieces). Without it, every Background voxel counts as outside."""
    if axis is None:
        return ndi.distance_transform_edt(~((labels == 0) | (labels == BARK)), sampling=zooms).astype(np.float32)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    it = max(1, int(round(OUTLINE_CLOSE_MM / min(sp))))
    st = ndi.generate_binary_structure(2, 1)
    exterior = np.zeros(labels.shape, bool)
    for z in range(labels.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        sl = labels[tuple(idx)]
        solid = sl > 0
        if solid.any():
            solid = ndi.binary_fill_holes(ndi.binary_closing(np.pad(solid, it), st, iterations=it)[it:-it, it:-it])
        exterior[tuple(idx)] = ~solid | (sl == BARK)
    return ndi.distance_transform_edt(~exterior, sampling=zooms).astype(np.float32)


def distance_to_bark(labels: np.ndarray, zooms: Sequence[float]) -> np.ndarray:
    """mm from each voxel to the nearest Bark voxel: how deep under the bark layer a piece lies. Unlike the distance to
    the outside, it ignores the scan's oblique end faces and open cracks, next to which real knots lie (DUB_18)."""
    return ndi.distance_transform_edt(labels != BARK, sampling=zooms).astype(np.float32)


def measure(labels: np.ndarray, inst: np.ndarray, n: int, pith: np.ndarray, zooms: Sequence[float], axis: int,
            d_out: Optional[np.ndarray] = None, d_bark: Optional[np.ndarray] = None) -> List[dict]:
    """One row per knot (module doc). d_out, d_bark: `depth_below_bark` and `distance_to_bark` of the labels, when
    already computed."""
    if n == 0:
        return []
    vox = float(np.prod(zooms))
    if d_out is None:
        d_out = depth_below_bark(labels, zooms, axis)
    if d_bark is None:
        d_bark = distance_to_bark(labels, zooms)
    rows = []
    objs = ndi.find_objects(inst)
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        pad = [slice(max(s.start - 3, 0), min(s.stop + 3, labels.shape[k])) for k, s in enumerate(sl)]
        m = inst[tuple(pad)] == i
        off = np.array([p.start for p in pad])
        idx = np.argwhere(m) + off
        r, th, z = _frame(labels.shape, axis, pith, zooms, idx)
        ok = np.isfinite(r)
        if ok.sum() < 3:
            continue
        r, th, z, idx = r[ok], th[ok], z[ok], idx[ok]
        r_in, r_out = float(r.min()), float(r.max())
        low = r <= np.quantile(r, 0.05)
        z_ins = float(np.median(z[low]))
        n_all = len(r)
        o = r >= CORE_MM                                 # the knot's own part: the core is shared with its neighbours
        if o.sum() >= 4:
            r, th, z = r[o], th[o], z[o]
        az = float(np.degrees(np.arctan2(np.sin(th).mean(), np.cos(th).mean())) % 360)
        # inclination: the principal axis of the knot in the (r, z) plane, as the angle from the radial direction
        # (0 = level, +-90 = along the log). A regression of z on r called a knot long along the log "level".
        incl = _incl(r, z)
        lo_r, hi_r = np.quantile(r, 0.1), np.quantile(r, 0.9)
        ends = {}
        for key, sel in (("in", r <= lo_r), ("out", r >= hi_r)):
            ends[f"z_{key}_mm"] = round(float(np.median(z[sel])), 1)
            ends[f"az_{key}_deg"] = round(float(np.degrees(np.arctan2(np.sin(th[sel]).mean(),
                                                                       np.cos(th[sel]).mean())) % 360), 1)
        # cross-sections across the knot's own axis (the first principal axis of its voxels in mm, oriented outward):
        # bins along the axis; the equivalent diameter of each cross-section and the short axis of the largest. Radial
        # bins would cut an inclined knot obliquely and overstate its diameter by 1/cos(inclination).
        idx_o = idx[o] if o.sum() >= 4 else idx            # idx is already the finite-r part
        P = idx_o * np.asarray(zooms, float)
        c0 = P.mean(axis=0)
        ev, vec = np.linalg.eigh(np.cov((P - c0).T)) if len(P) > 3 else (np.zeros(3), np.eye(3))
        ax_ = vec[:, -1]
        t = (P - c0) @ ax_
        if np.corrcoef(t, r)[0, 1] < 0 if np.ptp(t) > 0 and np.ptp(r) > 0 else False:
            t = -t
        perp = (P - c0) - np.outer(t, ax_)
        dmax = dout = minor = 0.0
        bins = np.floor((t - t.min()) / BIN_MM).astype(int)
        nb = int(bins.max()) + 1
        last = None
        widths, lobes = [], []
        u1, u2 = vec[:, 0], vec[:, 1]                     # the cross-section's own axes
        for b in range(nb):
            sel = bins == b
            if sel.sum() < 4:
                continue
            area = sel.sum() * vox / BIN_MM                  # mm2 of the cross-section across the axis
            d = 2.0 * np.sqrt(area / np.pi)
            widths.append(d)
            lobes.append(_lobes(perp[sel] @ u1, perp[sel] @ u2))
            last = d
            if d > dmax:
                dmax = d
                q = perp[sel]
                ev2 = np.linalg.eigvalsh(np.cov(q.T)) if len(q) > 3 else np.zeros(3)
                minor = float(4.0 * np.sqrt(max(np.sort(ev2)[-2], 0.0)))
        dout = last or 0.0
        axis_len = float(np.ptp(t)) if len(t) else 0.0
        rim = ndi.binary_dilation(m, S26, iterations=2) & ~m
        rimlab = labels[tuple(pad)][rim]
        depth = d_bark[tuple(idx.T)]                         # mm under the bark layer (its nearest Bark voxel)
        w = np.asarray(widths) if widths else np.zeros(1)
        q = max(1, len(w) // 4)
        lob = np.asarray(lobes) if lobes else np.zeros(1, int)
        rows.append({"knot": i, "volume_cm3": round(n_all * vox / 1000, 3), "azimuth_deg": round(az, 1),
                     "z_insert_mm": round(z_ins, 1), "inclination_deg": round(incl, 1),
                     "r_in_mm": round(r_in, 1), "r_out_mm": round(r_out, 1), "length_mm": round(r_out - r_in, 1),
                     "axis_length_mm": round(axis_len, 1),
                     "d_max_mm": round(dmax, 1), "d_out_mm": round(dout, 1), "minor_mm": round(minor, 1),
                     "reaches_surface": bool(d_out[tuple(idx.T)].min() <= SURFACE_MM),
                     "rot_share": round(float((rimlab == ROT).mean()) if rimlab.size else 0.0, 3), **ends,
                     "w_med_mm": round(float(np.median(w)), 1), "w_inner_mm": round(float(np.median(w[:2 * q])), 1),
                     "w_outer_mm": round(float(np.max(w[-q:])), 1),
                     "lobe_bins": int(np.sum(lob >= 2)), "lobes_max": int(lob.max()),
                     "depth_max_mm": round(float(depth.max()), 1), "steep": bool(abs(incl) >= STEEP_INCL)})
        rows[-1]["kind"] = kind(rows[-1])
    return rows


def _incl(r: np.ndarray, z: np.ndarray) -> float:
    if len(r) < 4 or (np.ptp(r) < 1 and np.ptp(z) < 1):
        return 0.0
    ev, vec = np.linalg.eigh(np.cov(np.vstack([r, z])))
    dr, dz = vec[:, -1]
    if dr < 0:
        dr, dz = -dr, -dz
    return float(np.degrees(np.arctan2(dz, dr)))


TRACE_W_MM = 10.0        # a bud (epicormic) trace: a strand (the labels draw it 4-12 mm wide round a 2-5 mm line) of
TRACE_ELONG = 5.0        # median cross-section up to TRACE_W_MM at least TRACE_ELONG times as long as wide, or up to
TRACE_W_LONG_MM = 13.0   # TRACE_W_LONG_MM when at least TRACE_ELONG_LONG times; longer than TRACE_LEN_MM and nearer
TRACE_ELONG_LONG = 7.0   # level than TRACE_INCL (spot check 2026-11-29: K04, K12, K14, K24, K33, K38 and K08)
TRACE_LEN_MM = 25.0
TRACE_INCL = 45.0        # one whose outer quarter reaches SHOOT_W_MM and SHOOT_RATIO times its median carries a shoot
SHOOT_W_MM = 10.0        # (an epicormic shoot, a pin-knot cluster: still a defect for grading)
SHOOT_RATIO = 1.4
EDGE_MM = 6.0            # a piece no farther than this from the bark layer: the inner bark or the bark itself, not a knot
STEEP_INCL = 60.0        # a knot within 30 degrees of the log axis (a branch turned up the stem); still a knot
SPECK_CM3 = 0.15


def _lobes(a: np.ndarray, b: np.ndarray, cell_mm: float = 1.0, min_cells: int = 3) -> int:
    """Separate blobs in a cross-section (points a, b in mm): connected cells of a cell_mm grid, each of min_cells or
    more. One knot is one blob; two knots that touch elsewhere are two blobs here."""
    if len(a) < 4:
        return 1
    ia = np.floor((a - a.min()) / cell_mm).astype(int)
    ib = np.floor((b - b.min()) / cell_mm).astype(int)
    g = np.zeros((ia.max() + 1, ib.max() + 1), bool)
    g[ia, ib] = True
    g = ndi.binary_closing(g, np.ones((2, 2), bool)) | g
    lab, n = ndi.label(g)
    if n <= 1:
        return 1
    return int(np.sum(np.bincount(lab.ravel())[1:] >= min_cells)) or 1


def kind(row: dict) -> str:
    """A descriptive class of a knot piece, from the spot check of 2026-11-29 (40 knots, the user's answers and
    Claude's reading): edge (a piece within EDGE_MM of the bark layer's inner edge: the wet inner bark the models call
    knot), speck (tiny), trace (a thin strand from the pith side outward: a bud/epicormic trace, with or without a shoot
    at its outer end, `shoot`), knot (the rest, steep ones included: `steep`)."""
    if row.get("depth_max_mm", 1e9) <= EDGE_MM:
        return "edge"
    if row["volume_cm3"] < SPECK_CM3:
        return "speck"
    w = max(row.get("w_med_mm", row["d_max_mm"]), 1e-6)
    el = row["axis_length_mm"] / w
    thin_inside = row.get("w_inner_mm", w) <= TRACE_W_LONG_MM       # a knot body at the pith with a thin tail is a knot
    if row["axis_length_mm"] >= TRACE_LEN_MM and abs(row["inclination_deg"]) <= TRACE_INCL and thin_inside and \
            ((w <= TRACE_W_MM and el >= TRACE_ELONG) or (w <= TRACE_W_LONG_MM and el >= TRACE_ELONG_LONG)):
        return "trace"
    return "knot"


def shoot(row: dict) -> bool:
    """A trace that ends in a shoot (its outer quarter at least SHOOT_W_MM across)."""
    wo = row.get("w_outer_mm", 0)
    return kind(row) == "trace" and wo >= SHOOT_W_MM and wo >= SHOOT_RATIO * row.get("w_med_mm", wo)


MERGE_AZ_DEG = 10.0      # pieces of one knot: the outer end of the inner piece and the inner end of the outer one
MERGE_GAP_MM = 10.0      # within this azimuth, radial gap (overlap down to -MERGE_OVERLAP_MM)
MERGE_OVERLAP_MM = 5.0
MERGE_DZ_MM = 10.0       # and this distance along the log


def merge_candidates(rows: List[dict]) -> List[Tuple[int, int, dict]]:
    """(inner knot, outer knot, geometry) for pairs that line up along one branch (the spec's rule 7.2)."""
    out = []
    for a in rows:
        for b in rows:
            if a is b or b["r_in_mm"] <= a["r_in_mm"] or b["r_out_mm"] <= a["r_out_mm"]:
                continue
            daz = abs((a["az_out_deg"] - b["az_in_deg"] + 180) % 360 - 180)
            gap = b["r_in_mm"] - a["r_out_mm"]
            dz = abs(a["z_out_mm"] - b["z_in_mm"])
            if daz <= MERGE_AZ_DEG and -MERGE_OVERLAP_MM <= gap <= MERGE_GAP_MM and dz <= MERGE_DZ_MM:
                out.append((a["knot"], b["knot"], {"daz": round(daz, 1), "gap_mm": round(gap, 1),
                                                   "dz_mm": round(dz, 1)}))
    return out


TOUCH_MM = 2.0           # fragments side by side: pieces this close,
TOUCH_AZ_DEG = 20.0      # within this azimuth of each other,
TOUCH_SMALL_CM3 = 1.0    # one of them small or thin (two big knots that touch are a whorl, not one knot)
TOUCH_THIN_MM = 8.0


def touching_pairs(inst: np.ndarray, rows: List[dict], zooms: Sequence[float], gap_mm: float = TOUCH_MM
                   ) -> List[Tuple[int, int, dict]]:
    """Pairs of knot pieces closer than gap_mm (fragments side by side, which `merge_candidates` misses because it asks
    for one piece outside the other), within TOUCH_AZ_DEG and one of them small (TOUCH_SMALL_CM3) or thin
    (w_med TOUCH_THIN_MM); `edge` pieces never join."""
    R = {r["knot"]: r for r in rows}
    pad = [int(np.ceil(gap_mm / z)) + 1 for z in zooms]
    objs = ndi.find_objects(inst)
    out, seen = [], set()
    for i, sl in enumerate(objs, 1):
        if sl is None or i not in R or R[i].get("kind") == "edge":
            continue
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, inst.shape[k])) for k, (s, p) in
                    enumerate(zip(sl, pad)))
        sub = inst[box]
        d = ndi.distance_transform_edt(sub != i, sampling=zooms)
        near = np.unique(sub[(d <= gap_mm) & (sub > 0) & (sub != i)])
        for j in near:
            j = int(j)
            a, b = min(i, j), max(i, j)
            if (a, b) in seen or j not in R or R[j].get("kind") == "edge":
                continue
            seen.add((a, b))
            ra, rb = R[a], R[b]
            daz = abs((ra["azimuth_deg"] - rb["azimuth_deg"] + 180) % 360 - 180)
            small = min(ra["volume_cm3"], rb["volume_cm3"]) < TOUCH_SMALL_CM3 or \
                min(ra.get("w_med_mm", 99), rb.get("w_med_mm", 99)) <= TOUCH_THIN_MM
            if daz <= TOUCH_AZ_DEG and small:
                out.append((a, b, {"daz": round(daz, 1), "touch_mm": gap_mm}))
    return out


SPLIT_LOBE_BINS = 2      # an instance with two blobs in at least this many cross-sections may be several knots;
SPLIT_H_MM = 1.0         # it is split at the saddles of its distance map (peaks at least this much above the saddle),
SPLIT_NECK = 0.6         # where the neck is narrower than this share of the thinner part's thickness,
SPLIT_MIN_CM3 = 0.15     # into parts of at least this volume


SPLIT_H_SHARE = 0.15     # and at least this share of the knot's thickest point (a big knot has shallow bumps);
SPLIT_DZ_MM = 15.0       # two knots in one instance are branches at different heights: parts this far apart along the
SPLIT_VOL_RATIO = 0.15   # log, the smaller at least this share of the larger (spot check: K05/29/31/35 apart 20-50 mm,
                         # ratios 0.4-1.0; the over-splits were slivers off big knots or parts round one void)


def _filled(m: np.ndarray, axis: int) -> np.ndarray:
    """The knot with its voids filled in each cross-section (a dead knot's cavity must not make two ridges)."""
    out = m.copy()
    st = ndi.generate_binary_structure(2, 1)
    for z in range(m.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        sl = m[tuple(idx)]
        if sl.any():
            c = ndi.binary_closing(np.pad(sl, 2), st, iterations=2)[2:-2, 2:-2]
            out[tuple(idx)] = ndi.binary_fill_holes(c | sl)
    return out


def split_merged(inst: np.ndarray, rows: List[dict], zooms: Sequence[float], axis: int = 2
                 ) -> Tuple[np.ndarray, int, Dict[int, list]]:
    """Split instances that are several knots joined by a narrow neck (the spot check's "several knots merged": K05,
    K29, K31, K35): watershed of the distance map of the knot with its voids filled (per cross-section, along `axis`)
    from its h-maxima (h = SPLIT_H_MM or SPLIT_H_SHARE of the thickest point), a split kept only where the neck between
    two parts is thinner than SPLIT_NECK of the thinner part. Only instances with lobe_bins >= SPLIT_LOBE_BINS are
    tried. (First version, without the filling, cut five dead or big single knots round their voids: K06/09/10/20/40.)
    Returns the new volume (ids renumbered 1..n), n and new id -> the old id it came from (parts of one split
    instance share it)."""
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    out = inst.copy()
    nxt = int(inst.max()) + 1
    src = {}
    vox = float(np.prod(zooms))
    objs = ndi.find_objects(inst)
    for r in rows:
        k = r["knot"]
        if r.get("lobe_bins", 0) < SPLIT_LOBE_BINS or r.get("kind") == "edge" or objs[k - 1] is None:
            continue
        box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in objs[k - 1])
        m = inst[box] == k
        body = _filled(m, axis)
        dt = ndi.distance_transform_edt(body, sampling=zooms)
        mk, nm = ndi.label(h_maxima(dt, max(SPLIT_H_MM, SPLIT_H_SHARE * float(dt.max()))), S26)
        if nm < 2:
            continue
        ws = watershed(-dt, mk, mask=body)
        ws[~m] = 0
        sizes = np.bincount(ws.ravel(), minlength=nm + 1) * vox / 1000
        parts = [i for i in range(1, nm + 1) if sizes[i] >= SPLIT_MIN_CM3]
        if len(parts) < 2:
            continue
        # the neck between two parts: the largest distance value on their common boundary
        keep = set(parts)
        thick = {i: float(dt[ws == i].max()) for i in parts}
        for i in parts:
            for j in parts:
                if j <= i:
                    continue
                touch = (ws == i) & ndi.binary_dilation(ws == j, S26)
                if touch.any() and float(dt[touch].max()) >= SPLIT_NECK * min(thick[i], thick[j]):
                    keep.discard(j)                      # a broad joint: one knot
                    ws[ws == j] = i
        # parts must be two branches: apart along the log and of comparable size
        ax_mm = float(zooms[axis])
        info = {}
        for i in keep:
            pts = np.nonzero(ws == i)
            info[i] = (float(np.mean(pts[axis])) * ax_mm, len(pts[0]))
        for i in sorted(keep, key=lambda i: -info[i][1]):
            for j in sorted(keep, key=lambda j: -info[j][1]):
                if j == i or i not in keep or j not in keep or info[j][1] > info[i][1]:
                    continue
                if abs(info[i][0] - info[j][0]) < SPLIT_DZ_MM or info[j][1] < SPLIT_VOL_RATIO * info[i][1]:
                    ws[ws == j] = i
                    keep.discard(j)
        if len(set(np.unique(ws[m])) & keep) < 2:
            continue
        # small leftovers join their neighbour part; the largest part keeps the old id
        for i in range(1, nm + 1):
            if i not in keep and (ws == i).any():
                grown = ndi.grey_dilation(np.where(np.isin(ws, list(keep)), ws, 0), footprint=S26)
                ws[(ws == i)] = grown[ws == i]
        order = sorted({int(v) for v in np.unique(ws[m]) if v in keep}, key=lambda i: -(ws == i).sum())
        sub = out[box]
        for i in order[1:]:
            sub[(ws == i) & m] = nxt
            src[nxt] = k
            nxt += 1
    ids = np.unique(out)
    ids = ids[ids > 0]
    lut = np.zeros(int(out.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    origin = {int(lut[i]): int(src.get(int(i), int(i))) for i in ids}
    return lut[out], len(ids), origin


def merge(inst: np.ndarray, pairs: List[Tuple[int, int, dict]]) -> Tuple[np.ndarray, int, Dict[int, List[int]]]:
    """Relabel *inst* so that paired pieces share one id (ids renumbered 1..n in order of their smallest old id).
    Returns the new volume, n, and new id -> old ids."""
    n_old = int(inst.max())
    parent = list(range(n_old + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = sorted({find(i) for i in range(1, n_old + 1)})
    new_id = {r: k + 1 for k, r in enumerate(roots)}
    lut = np.zeros(n_old + 1, np.int32)
    groups: Dict[int, List[int]] = {}
    for i in range(1, n_old + 1):
        lut[i] = new_id[find(i)]
        groups.setdefault(int(lut[i]), []).append(i)
    return lut[inst], len(roots), groups


def knot_table(labels: np.ndarray, ct: np.ndarray, zooms: Sequence[float], axis: int,
               pith: Optional[np.ndarray] = None) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    """The knots of one log: (rows, instance volume, pith line). *pith* from `pith.pith_line` unless given."""
    from wood_seg.analysis.pith import pith_line

    if pith is None:
        pith = pith_line(ct, labels, zooms, axis)
    inst, n = instances(labels, pith, zooms, axis)
    return measure(labels, inst, n, pith, zooms, axis), inst, pith


def match(ref_inst: np.ndarray, ref_rows: List[dict], pred_inst: np.ndarray, pred_rows: List[dict]) -> dict:
    """Detection of the reference knots by the predicted ones (the predicted knot overlapping a reference knot most),
    and the errors of the matched pairs' measurements (predicted - reference)."""
    both = (ref_inst > 0) & (pred_inst > 0)
    pairs: Dict[int, Dict[int, int]] = {}
    for a, b in zip(ref_inst[both].tolist(), pred_inst[both].tolist()):
        pairs.setdefault(a, {}).setdefault(b, 0)
        pairs[a][b] += 1
    R = {r["knot"]: r for r in ref_rows}
    P = {r["knot"]: r for r in pred_rows}
    matched, used = [], set()
    for a in sorted(pairs, key=lambda k: -sum(pairs[k].values())):
        b = max(pairs[a], key=pairs[a].get)
        if a in R and b in P and b not in used:
            used.add(b)
            matched.append((R[a], P[b]))
    err = {}
    for key in ("d_max_mm", "d_out_mm", "minor_mm", "length_mm", "z_insert_mm", "inclination_deg"):
        e = np.array([p[key] - r[key] for r, p in matched], float)
        err[key] = {"bias": round(float(e.mean()), 2) if e.size else None,
                    "sd": round(float(e.std(ddof=1)), 2) if e.size > 1 else None,
                    "mae": round(float(np.abs(e).mean()), 2) if e.size else None}
    daz = np.array([((p["azimuth_deg"] - r["azimuth_deg"] + 180) % 360) - 180 for r, p in matched], float)
    err["azimuth_deg"] = {"mae": round(float(np.abs(daz).mean()), 2) if daz.size else None}
    n_ref, n_pred = len(R), len(P)
    rec = len(matched) / n_ref if n_ref else float("nan")
    prec = len(used) / n_pred if n_pred else float("nan")
    return {"ref": n_ref, "pred": n_pred, "matched": len(matched), "recall": rec, "precision": prec, "errors": err}
