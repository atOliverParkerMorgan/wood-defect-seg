"""The log report for sawmills (docs/specs/SAWMILL_LAYERS.md): what a sawmill decides a log by, measured from the
labels, the anatomy layer, the pith line and the knot table. Run from the data repo, in a job.

    python log_report.py OUT_DIR CASE...

Reads the release labels, ANATOMY_DIR/<case>.nii.gz (scripts/saw/anatomy_layer.py), the pith line (PITH_DIR,
pith_check.pith_choice), KNOT_DIR/<case>.csv (knot table v2) and DRY_DIR/<case>.json. Writes OUT_DIR/<case>.json.
Every STEP-th slice without label 7 is measured; "under bark" = the wood under the inner bark (anatomy 1, 2, 5),
"over bark" = everything labelled but label 7.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

STEP = 5
END_MM = 50.0              # the end diameters: median over this much of each end
END_FACE_MM = 10.0         # what a grader sees on an end face: the measured sections this close to each end
HEART_FRAC = 0.3           # a crack within this share of the radius from the pith: a heart check
SURFACE_FRAC = 0.75        # beyond this share of the radius: a surface check
KNOT, ROT, BARK, CRACK, INSECT = 2, 3, 4, 5, 6
ANAT = Path(os.environ.get("ANATOMY_DIR", "data/derived/anatomy/2026-11-26"))
KDIR = Path(os.environ.get("KNOT_DIR", "data/derived/knots/2026-11-26"))
DRY = Path(os.environ.get("DRY_DIR", "data/derived/dry_band/2026-11-26"))
PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
ANGLES = np.radians(np.arange(0, 180, 2.0))


def _feret(mask: np.ndarray, sp) -> tuple:
    """Smallest and largest caliper diameter (mm) of a slice mask."""
    e = mask & ~ndi.binary_erosion(mask)
    ys, xs = np.nonzero(e)
    if len(ys) < 3:
        return 0.0, 0.0
    P = np.stack([ys * sp[0], xs * sp[1]], 1)
    proj = P @ np.stack([np.sin(ANGLES), np.cos(ANGLES)])
    w = proj.max(0) - proj.min(0)
    return float(w.min()), float(w.max())


def _eqd(area_px: float, sp) -> float:
    return float(2 * np.sqrt(area_px * sp[0] * sp[1] / np.pi))


MIN_CRACK_MM3 = 20.0
MIN_GALLERY_MM3 = 20.0
RING_SHAKE_RATIO = 2.0


MIN_CRACK_MM2 = 4.0
RING_MIN_FRAC = 0.2      # a ring shake lies at least this share of the radius out (DUB_25: pith checks were typed so)


def crack_types_slice(Lz: np.ndarray, pith_yx, sp, radius_mm: float) -> dict:
    """Crack pieces of one cross-section (2D components of at least MIN_CRACK_MM2) by type: heart_check (reaches within
    HEART_FRAC of the radius from the pith), ring_shake (arc at least RING_SHAKE_RATIO x its radial extent and 10 mm,
    at least RING_MIN_FRAC of the radius out),
    surface_check (reaches beyond SURFACE_FRAC), other. Per type: area, the longest arc, the longest radial extent.
    Typed per section, so radial checks that join along the log into one network stay radial."""
    m = Lz == CRACK
    out = {}
    if not m.any():
        return out
    lab, n = ndi.label(m)
    ys, xs = np.nonzero(m)
    ids = lab[ys, xs]
    dy, dx = (ys - pith_yx[0]) * sp[0], (xs - pith_yx[1]) * sp[1]
    r = np.hypot(dy, dx)
    th = np.arctan2(dy, dx)
    px = sp[0] * sp[1]
    for i in range(1, n + 1):
        sel = ids == i
        if sel.sum() * px < MIN_CRACK_MM2:
            continue
        ri, ti = r[sel], th[sel]
        radial = float(np.percentile(ri, 95) - np.percentile(ri, 5))
        a = np.sort(np.mod(ti, 2 * np.pi))
        span = 2 * np.pi - np.diff(np.concatenate([a, a[:1] + 2 * np.pi])).max()
        arc = float(span * np.median(ri))
        # a crack through or near the pith spans a wide angle round it: it is a heart check, not a ring shake
        t = ("heart_check" if ri.min() <= HEART_FRAC * radius_mm else
             "ring_shake" if arc >= max(RING_SHAKE_RATIO * radial, 10.0) and np.median(ri) >= RING_MIN_FRAC * radius_mm
             else "surface_check" if ri.max() >= SURFACE_FRAC * radius_mm else "other")
        o = out.setdefault(t, {"area_mm2": 0.0, "max_arc_mm": 0.0, "max_radial_mm": 0.0})
        o["area_mm2"] += float(sel.sum() * px)
        o["max_arc_mm"] = max(o["max_arc_mm"], arc)
        o["max_radial_mm"] = max(o["max_radial_mm"], radial)
    return out


def crack_types(L: np.ndarray, pith: np.ndarray, zooms, axis: int, radius_mm: float) -> dict:
    """Crack components (26-connected, at least MIN_CRACK_MM3) by type: ring_shake (arc >= RING_SHAKE_RATIO x radial
    extent), heart_check (reaches within HEART_FRAC of the radius from the pith), surface_check (reaches beyond
    SURFACE_FRAC), other. Per type: count, volume, the longest along the log; the longest ring shake's arc."""
    from wood_seg.analysis.knots import _frame

    m = L == CRACK
    out = {t: {"n": 0, "volume_cm3": 0.0, "max_length_mm": 0.0} for t in ("ring_shake", "heart_check",
                                                                           "surface_check", "other")}
    out["ring_shake"]["max_arc_mm"] = 0.0
    if not m.any():
        return {"types": out}
    lab, n = ndi.label(m, np.ones((3, 3, 3), bool))
    vox = float(np.prod(zooms))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        idx = np.argwhere(lab[sl] == i) + np.array([s.start for s in sl])
        if len(idx) * vox < MIN_CRACK_MM3:
            continue
        if len(idx) > 20000:
            idx = idx[np.random.default_rng(0).choice(len(idx), 20000, replace=False)]
        r, th, z = _frame(L.shape, axis, pith, zooms, idx)
        ok = np.isfinite(r)
        if ok.sum() < 5:
            continue
        r, th, z = r[ok], th[ok], z[ok]
        radial = float(np.percentile(r, 95) - np.percentile(r, 5))
        # the angular span: the smallest arc holding 90 % of the points
        a = np.sort(np.mod(th, 2 * np.pi))
        gaps = np.diff(np.concatenate([a, a[:1] + 2 * np.pi]))
        span = 2 * np.pi - gaps.max()
        arc = float(span * np.median(r))
        t = ("ring_shake" if arc >= RING_SHAKE_RATIO * max(radial, 1.0) else
             "heart_check" if r.min() <= HEART_FRAC * radius_mm else
             "surface_check" if r.max() >= SURFACE_FRAC * radius_mm else "other")
        o = out[t]
        o["n"] += 1
        o["volume_cm3"] = round(o["volume_cm3"] + int((lab[sl] == i).sum()) * vox / 1000, 2)
        o["max_length_mm"] = round(max(o["max_length_mm"], float(np.ptp(z))), 1)
        if t == "ring_shake":
            o["max_arc_mm"] = round(max(o["max_arc_mm"], arc), 1)
    return {"types": out}


def insect_shapes_of(L: np.ndarray, zooms, axis: int) -> dict:
    """Insect components of at least MIN_GALLERY_MM3 by shape (scripts/saw/insect_shapes.py): round holes, and branched
    tunnels (long thin sections) at least 3 mm under the bark or at the cambium. The deep branched tunnels lie in one
    cross-section (88 % extend at most 10 mm along the log): pinhole galleries (ambrosia beetles) on the stored logs,
    insect by the 2026-10-25 convention. (A first reading as drying cracks was wrong and is withdrawn.)"""
    from insect_shapes import CRACK_ELONG, CRACK_LEN_MM, CRACK_SKEL_MM, CRACK_THICK_MM, section_shape, skeleton_shape

    from wood_seg.analysis import knots as K

    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    vox = float(np.prod(zooms))
    ins = L == INSECT
    out = {"volume_cm3": round(float(ins.sum()) * vox / 1000, 1), "galleries": 0, "round_cm3": 0.0,
           "tunnels_deep_cm3": 0.0, "tunnels_cambium_cm3": 0.0, "deepest_mm": 0.0}
    if not ins.any():
        return out
    comp, n = ndi.label(ins, np.ones((3, 3, 3), bool))
    depth = K.depth_below_bark(L, zooms, axis)
    for i, sl in enumerate(ndi.find_objects(comp), 1):
        m = comp[sl] == i
        v = float(m.sum()) * vox
        if v < MIN_GALLERY_MM3:
            continue
        per = m.sum(axis=tuple(a for a in range(3) if a != axis))
        idx = [slice(None)] * 3
        idx[axis] = int(np.argmax(per))
        length, width = section_shape(m[tuple(idx)], sp)
        skel, thick = skeleton_shape(m[tuple(idx)], sp)
        crack = (length >= CRACK_LEN_MM and length >= CRACK_ELONG * width) or (skel >= CRACK_SKEL_MM and
                                                                               thick <= CRACK_THICK_MM)
        out["galleries"] += 1
        dm = depth[sl][m]
        out["deepest_mm"] = max(out["deepest_mm"], float(dm.max()))
        if not crack:
            out["round_cm3"] += v / 1000
        elif float(np.median(dm)) >= 3.0:
            out["tunnels_deep_cm3"] += v / 1000
        else:
            out["tunnels_cambium_cm3"] += v / 1000
    for k in ("round_cm3", "tunnels_deep_cm3", "tunnels_cambium_cm3", "deepest_mm"):
        out[k] = round(out[k], 1)
    return out


def end_face(rows: list, d_ub) -> dict:
    """What a grader sees on one end face (the sections within END_FACE_MM of it): the largest crack of each type,
    rot, the pith's offset from the centre."""
    def mx(t, k):
        return round(max([(r["crack_types"].get(t) or {}).get(k, 0.0) for r in rows], default=0.0), 1)
    ecc = [r["ecc"] for r in rows if np.isfinite(r["ecc"])]
    return {"d_ub_mm": round(float(np.median(d_ub)), 1),
            "heart_check_radial_mm": mx("heart_check", "max_radial_mm"),
            "ring_shake_arc_mm": mx("ring_shake", "max_arc_mm"),
            "surface_check_radial_mm": mx("surface_check", "max_radial_mm"),
            "rot_share": round(max([r["rot_share"] for r in rows], default=0.0), 4),
            "pith_ecc_mm": round(float(np.median(ecc)), 1) if ecc else None}


def one(case: str, out: Path) -> dict:
    lp, _ = paths(case)
    lab = volumes.load(lp, np.uint8)
    L = lab.data
    zooms = lab.zooms
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    za = float(zooms[axis])
    A = volumes.load(ANAT / f"{case}.nii.gz", np.uint8).data
    ch = pith_choice(case, PDIR)
    pith = np.load(ch["npz"])["line"].astype(float)
    n = L.shape[axis]
    rows = []
    for z in range(0, n, STEP):
        Lz = np.asarray(slice_of(L, axis, z))
        if (Lz == 7).any() or not (Lz > 0).any():
            continue
        Az = np.asarray(slice_of(A, axis, z))
        ob = Lz > 0
        inside = np.isin(Az, (1, 2, 3, 5))
        ub = np.isin(Az, (1, 2, 5))
        if ub.sum() < 1000:
            continue
        cy, cx = ndi.center_of_mass(ub)
        dmin, dmax = _feret(ub, sp)
        r_ub = _eqd(ub.sum(), sp) / 2
        yy, xx = np.nonzero(ub)
        py, px = pith[z]
        rr = np.hypot((yy - py) * sp[0], (xx - px) * sp[1])
        lz = Lz[yy, xx]
        crack_r = rr[lz == CRACK] / r_ub
        rot = lz == ROT
        ct_slice = crack_types_slice(Lz, (py, px), sp, r_ub) if np.isfinite(py) else {}
        rows.append({"z": z, "d_ob": _eqd(ob.sum(), sp), "d_in": _eqd(inside.sum(), sp), "d_ub": 2 * r_ub,
                     "crack_types": ct_slice,
                     "dmin": dmin, "dmax": dmax, "cy": cy * sp[0], "cx": cx * sp[1],
                     "ecc": float(np.hypot((py - cy) * sp[0], (px - cx) * sp[1])) if np.isfinite(py) else np.nan,
                     "rot_share": float(rot.mean()), "rot_r": float(np.median(rr[rot]) / r_ub) if rot.any() else None,
                     "heart_check": bool((crack_r <= HEART_FRAC).sum() * sp[0] * sp[1] >= 5.0),
                     "surface_check": bool((crack_r >= SURFACE_FRAC).sum() * sp[0] * sp[1] >= 5.0),
                     "crack_r_span": float(crack_r.max() - crack_r.min()) if len(crack_r) > 3 else 0.0,
                     "insect_mm2": float((lz == INSECT).sum() * sp[0] * sp[1]),
                     "inner_bark_mm": _eqd(inside.sum(), sp) / 2 - r_ub,
                     "outer_bark_mm": _eqd(ob.sum(), sp) / 2 - _eqd(inside.sum(), sp) / 2})
    zmm = np.array([r["z"] for r in rows]) * za
    length_m = (zmm[-1] - zmm[0]) / 1000 if len(zmm) > 1 else 0.0
    end = int(END_MM / (STEP * za))
    face = max(1, int(round(END_FACE_MM / (STEP * za))))

    def col(k):
        return np.array([r[k] for r in rows], float)

    d_ub, d_ob = col("d_ub"), col("d_ob")
    slope = np.polyfit(zmm / 1000, d_ub, 1)[0] if len(zmm) > 2 else 0.0       # mm per m along the scan axis
    C = np.stack([col("cy"), col("cx")], 1)
    chord = C[-1] - C[0]
    u = chord / (np.linalg.norm(chord) + 1e-9)
    rel = C - C[0]
    dev = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0]) if np.linalg.norm(chord) > 1e-6 else np.linalg.norm(rel, axis=1)
    ecc = col("ecc")
    ov = (col("dmax") - col("dmin")) / np.maximum(col("dmax"), 1e-6)
    # knots
    krows = list(csv.DictReader(open(KDIR / f"{case}.csv"))) if (KDIR / f"{case}.csv").exists() else []
    kn = [r for r in krows if r["kind"] == "knot"]
    fl = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else 0.0  # noqa: E731
    big = sorted(kn, key=lambda r: -fl(r, "d_max_mm"))
    knots_doc = {"n": len(krows), "by_kind": {k: sum(r["kind"] == k for r in krows)
                                              for k in ("knot", "trace", "speck", "edge")},
                 "knot_per_m": round(len(kn) / length_m, 1) if length_m else None,
                 "knot_d10_per_m": round(sum(fl(r, "d_max_mm") >= 10 for r in kn) / length_m, 1) if length_m else None,
                 "knot_d_max_mm": round(fl(big[0], "d_max_mm"), 1) if big else None,
                 "knot_minor_of_largest_mm": round(fl(big[0], "minor_mm"), 1) if big else None,
                 "knots_reaching_surface": sum(r.get("reaches_surface") in ("True", "true", "1") for r in kn),
                 "steep": sum(r.get("steep") in ("True", "true", "1") for r in kn),
                 "traces": sum(r["kind"] == "trace" for r in krows),
                 "traces_with_shoot": sum(r.get("shoot") in ("True", "true", "1") for r in krows),
                 "rot_rim_knots": sum(fl(r, "rot_share") >= 0.2 for r in kn)}
    # cracks as 3D components, typed by their shape round the pith: a ring shake runs along a ring (its arc much
    # longer than its radial extent), a heart check runs out from the pith, a surface check in from the outside
    cracks = {"types": {}}
    for t in ("ring_shake", "heart_check", "surface_check", "other"):
        per = [r["crack_types"].get(t) for r in rows]
        have = [p for p in per if p]
        cracks["types"][t] = {"share_of_length": round(len(have) / max(len(rows), 1), 3),
                              "volume_cm3": round(sum(p["area_mm2"] for p in have) * STEP * za / 1000, 2),
                              "max_arc_mm": round(max([p["max_arc_mm"] for p in have], default=0.0), 1),
                              "max_radial_mm": round(max([p["max_radial_mm"] for p in have], default=0.0), 1)}
    # insects as 3D components
    insect_doc = insect_shapes_of(L, zooms, axis)
    dry = json.loads((DRY / f"{case}.json").read_text()) if (DRY / f"{case}.json").exists() else None
    anat = json.loads((ANAT / f"{case}.json").read_text()) if (ANAT / f"{case}.json").exists() else {}
    ib_vis = (anat.get("inner_bark") or {}).get("visible_share", 0) or 0
    # fresh or stored: wet inner bark shows on fresh logs and is gone on stored ones, where the outer sapwood dried
    # into the dark band; the two never appear on the same log (2026-11-29: 4 logs with inner bark, 8 with the band)
    condition = "fresh (wet inner bark)" if ib_vis >= 0.2 else "stored (dry outer band)" if dry else "neither visible"
    rot_r = [r["rot_r"] for r in rows if r["rot_r"] is not None]
    doc = {"case": case, "labels": str(lp), "release": str(_release()), "pith_line": ch["line"],
           "pith_ok": ch["pith_ok"], "length_m": round(length_m, 3),
           "diameter": {"under_bark_ends_mm": [round(float(np.median(d_ub[:end])), 1),
                                               round(float(np.median(d_ub[-end:])), 1)],
                        "under_bark_mid_mm": round(float(np.median(d_ub[len(d_ub) // 3: 2 * len(d_ub) // 3])), 1),
                        "over_bark_mid_mm": round(float(np.median(d_ob[len(d_ob) // 3: 2 * len(d_ob) // 3])), 1),
                        "taper_mm_per_m": round(float(slope), 1),
                        "ovality_median": round(float(np.median(ov)), 3)},
           "volume": {"under_bark_cm3": round(float(np.sum(np.pi * (d_ub / 2) ** 2) * STEP * za / 1000), 1),
                      "huber_cm3": round(float(np.pi * (np.median(d_ub[len(d_ub) // 3: 2 * len(d_ub) // 3]) / 2) ** 2
                                               * length_m * 1000 / 1000), 1),
                      "over_bark_cm3": round(float(np.sum(np.pi * (d_ob / 2) ** 2) * STEP * za / 1000), 1),
                      "inner_bark_share_of_ub_pct": round(100 * float(np.median(
                          (col("d_in") ** 2 - d_ub ** 2) / np.maximum(d_ub ** 2, 1e-6))), 2)},
           "sweep_mm": round(float(dev.max()), 1), "sweep_mm_per_m": round(float(dev.max()) / length_m, 1)
           if length_m else None,
           "pith": {"eccentricity_median_mm": round(float(np.nanmedian(ecc)), 1),
                    "eccentricity_max_mm": round(float(np.nanmax(ecc)), 1),
                    "eccentricity_share_of_radius": round(float(np.nanmedian(ecc / (d_ub / 2))), 3)},
           "bark": {"outer_mm": round(float(np.median(col("outer_bark_mm"))), 1),
                    "inner_mm": round(float(np.median(col("inner_bark_mm"))), 2)},
           "knots": knots_doc,
           "cracks": {"heart_check_share_of_length": round(float(np.mean([r["heart_check"] for r in rows])), 3),
                      "surface_check_share_of_length": round(float(np.mean([r["surface_check"] for r in rows])), 3),
                      "crack_volume_cm3": round(float((L == CRACK).sum() * np.prod(zooms) / 1000), 1),
                      **cracks},
           "rot": {"share_of_volume": round(float(np.mean(col("rot_share"))), 4),
                   "max_share_of_section": round(float(col("rot_share").max()), 3),
                   "position": None if not rot_r else ("central" if np.median(rot_r) < 0.4 else
                                                       "peripheral" if np.median(rot_r) > 0.7 else "mid")},
           "insect": insect_doc,
           "dry_band": None if not dry else {"width_median_mm": dry["width_median_mm"]},
           "condition": condition, "inner_bark_visible_share": ib_vis,
           "ends": [end_face(rows[:face], d_ub[:face]), end_face(rows[-face:], d_ub[-face:])],
           "series": {"z": [int(r["z"]) for r in rows], "d_ub_mm": [round(float(v), 1) for v in d_ub],
                      "rot_share": [round(r["rot_share"], 4) for r in rows],
                      "heart_radial_mm": [round((r["crack_types"].get("heart_check") or {}).get("max_radial_mm", 0.0), 1)
                                          for r in rows],
                      "ring_arc_mm": [round((r["crack_types"].get("ring_shake") or {}).get("max_arc_mm", 0.0), 1)
                                      for r in rows],
                      "insect_mm2": [round(r["insect_mm2"], 1) for r in rows]}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(case, json.dumps({k: doc[k] for k in ("length_m", "diameter", "sweep_mm", "pith")}), flush=True)
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
