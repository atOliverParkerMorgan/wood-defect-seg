"""Indicative log grade A-D from the log report, the knot table and the knot states (docs/specs/SAWMILL_LAYERS.md).

The structure of EN 1316-1 (oak), with the placeholder limits of configs/sawmill_grade.yaml; it is not the standard's
grade. Two views of each log: `visible` (end faces and mantle, what a grader sees) and `ct` (all of it). The gap
between them is what the scan adds.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import yaml

CLASSES = ("A", "B", "C", "D")
UNSOUND = {"dead", "partly"}
TRUE = {"True", "true", "1", True}


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def features(report: Mapping, knots: Iterable[Mapping], states: Mapping[str, str], min_knot_mm: float) -> dict:
    """The graded features of one log in both views. `states` maps the knot id (as text) to sound / dead / partly."""
    length = max(_f(report.get("length_m")), 1e-6)
    d_mid = _f(report["diameter"]["under_bark_mid_mm"])
    big = [r for r in knots if r.get("kind") == "knot" and _f(r.get("d_max_mm")) >= min_knot_mm]

    def knot_part(rows):
        sound = [_f(r["d_max_mm"]) for r in rows if states.get(str(r["knot"])) == "sound"]
        unsound = [_f(r["d_max_mm"]) for r in rows if states.get(str(r["knot"])) != "sound"]
        return {"sound_knot_max_mm": max(sound, default=0.0), "sound_knots_per_m": len(sound) / length,
                "unsound_knot_max_mm": max(unsound, default=0.0), "unsound_knots_per_m": len(unsound) / length,
                "knots_without_state": sum(str(r["knot"]) not in states for r in rows)}

    ends = report.get("ends") or []
    cr = (report.get("cracks") or {}).get("types") or {}
    ins = report.get("insect") or {}
    pith = report.get("pith") or {}
    rot = report.get("rot") or {}

    def end_max(key, per_d=False):
        vals = []
        for e in ends:
            v = e.get(key)
            if v is None:
                continue
            vals.append(_f(v) / max(_f(e.get("d_ub_mm"), d_mid), 1e-6) if per_d else _f(v))
        return max(vals, default=0.0)

    common = {"min_mid_diameter_mm": d_mid, "sweep_mm_per_m": _f(report.get("sweep_mm_per_m"))}
    visible = {**common, **knot_part([r for r in big if r.get("reaches_surface") in TRUE]),
               "pith_offset_share_of_d": end_max("pith_ecc_mm", per_d=True),
               "heart_check_share_of_d": end_max("heart_check_radial_mm", per_d=True),
               "ring_shake_share_of_circumference": end_max("ring_shake_arc_mm", per_d=True) / 3.14159,
               "surface_check_mm": end_max("surface_check_radial_mm"),
               "rot_share_of_section": end_max("rot_share"),
               "insect_cm3": _f(ins.get("round_cm3"))}
    ct = {**common, **knot_part(big),
          "pith_offset_share_of_d": _f(pith.get("eccentricity_max_mm")) / max(d_mid, 1e-6),
          "heart_check_share_of_d": _f((cr.get("heart_check") or {}).get("max_radial_mm")) / max(d_mid, 1e-6),
          "ring_shake_share_of_circumference": _f((cr.get("ring_shake") or {}).get("max_arc_mm"))
          / (3.14159 * max(d_mid, 1e-6)),
          "surface_check_mm": _f((cr.get("surface_check") or {}).get("max_radial_mm")),
          "rot_share_of_section": _f(rot.get("max_share_of_section")),
          "insect_cm3": _f(ins.get("round_cm3")) + _f(ins.get("tunnels_deep_cm3"))}
    return {"visible": visible, "ct": ct}


def misses(feat: Mapping, limits: Mapping) -> list:
    """The features of `feat` outside one class's limits: (feature, value, limit)."""
    out = []
    for k, lim in limits.items():
        if lim is None or k not in feat:
            continue
        v = feat[k]
        bad = v < lim if k.startswith("min_") else v > lim + 1e-9
        if bad:
            out.append((k, round(float(v), 3), lim))
    return out


def grade(feat: Mapping, config: Mapping) -> dict:
    """The best class whose limits `feat` all meets ("reject" below D), and what keeps it from each better class."""
    held = {}
    for c in CLASSES:
        m = misses(feat, config["classes"][c])
        if not m:
            return {"grade": c, "held_back_by": held}
        held[c] = m
    return {"grade": "reject", "held_back_by": held}


GROUPS = {"knots": ("sound_knot_max_mm", "sound_knots_per_m", "unsound_knot_max_mm", "unsound_knots_per_m"),
          "cracks": ("heart_check_share_of_d", "ring_shake_share_of_circumference", "surface_check_mm"),
          "rot": ("rot_share_of_section",), "insect": ("insect_cm3",),
          "shape": ("sweep_mm_per_m", "pith_offset_share_of_d"), "diameter": ("min_mid_diameter_mm",)}


def per_group(feat: Mapping, config: Mapping) -> dict:
    """The best class each group of features (GROUPS) allows on its own; with the grade, it shows which defect sets it
    and, across views, which ones the scan changes."""
    out = {}
    for g, keys in GROUPS.items():
        out[g] = "reject"
        for c in CLASSES:
            lim = {k: v for k, v in config["classes"][c].items() if k in keys}
            if not misses(feat, lim):
                out[g] = c
                break
    return out


def grade_log(report: Mapping, knots: Iterable[Mapping], states: Mapping[str, str], config: Mapping,
              ignore: Iterable[str] = ()) -> dict:
    """Both views of one log; `ignore` drops features (e.g. the diameter, to see the defects alone)."""
    feats = features(report, list(knots), states, float(config.get("min_knot_mm", 10)))
    cfg = {"classes": {c: {k: v for k, v in lim.items() if k not in set(ignore)}
                       for c, lim in config["classes"].items()}}
    return {v: {"features": {k: round(float(x), 3) for k, x in f.items()}, **grade(f, cfg),
                "by_group": per_group(f, cfg)}
            for v, f in feats.items()}
