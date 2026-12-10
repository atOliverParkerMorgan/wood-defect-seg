from pathlib import Path

from wood_seg.analysis import log_grade

CFG = log_grade.load_config(Path(__file__).resolve().parents[1] / "configs" / "sawmill_grade.yaml")


def _report(**kw):
    r = {"length_m": 0.5,
         "diameter": {"under_bark_mid_mm": 450.0},
         "sweep_mm_per_m": 5.0,
         "pith": {"eccentricity_max_mm": 10.0},
         "cracks": {"types": {}},
         "rot": {"max_share_of_section": 0.0},
         "insect": {"round_cm3": 0.0, "tunnels_deep_cm3": 0.0},
         "ends": [{"d_ub_mm": 450.0, "heart_check_radial_mm": 0.0, "ring_shake_arc_mm": 0.0,
                   "surface_check_radial_mm": 0.0, "rot_share": 0.0, "pith_ecc_mm": 10.0}] * 2}
    r.update(kw)
    return r


def _knot(i, d, surface=False):
    return {"knot": i, "kind": "knot", "d_max_mm": d, "reaches_surface": "True" if surface else "False"}


def test_clear_log_is_a():
    g = log_grade.grade_log(_report(), [], {}, CFG)
    assert g["visible"]["grade"] == "A" and g["ct"]["grade"] == "A"


def test_hidden_dead_knot_only_lowers_the_ct_grade():
    knots = [_knot(1, 30.0, surface=False)]
    g = log_grade.grade_log(_report(), knots, {"1": "dead"}, CFG)
    assert g["visible"]["grade"] == "A"
    assert g["ct"]["grade"] == "C"                       # an unsound knot of 30 mm: C allows up to 40 mm
    assert ("unsound_knot_max_mm", 30.0, 0) in g["ct"]["held_back_by"]["B"]


def test_small_knots_do_not_count_and_missing_state_is_unsound():
    knots = [_knot(1, 6.0, surface=True), _knot(2, 25.0, surface=True)]
    g = log_grade.grade_log(_report(), knots, {}, CFG)
    f = g["visible"]["features"]
    assert f["unsound_knot_max_mm"] == 25.0 and f["sound_knots_per_m"] == 0.0 and f["knots_without_state"] == 1


def test_rot_beyond_d_is_reject_and_diameter_can_be_ignored():
    r = _report(rot={"max_share_of_section": 0.4})
    assert log_grade.grade_log(r, [], {}, CFG)["ct"]["grade"] == "reject"
    thin = _report(diameter={"under_bark_mid_mm": 280.0})
    assert log_grade.grade_log(thin, [], {}, CFG)["ct"]["grade"] == "C"
    assert log_grade.grade_log(thin, [], {}, CFG, ignore=["min_mid_diameter_mm"])["ct"]["grade"] == "A"


def test_end_face_crack_is_visible():
    ends = [{"d_ub_mm": 450.0, "heart_check_radial_mm": 120.0, "ring_shake_arc_mm": 0.0,
             "surface_check_radial_mm": 0.0, "rot_share": 0.0, "pith_ecc_mm": 10.0},
            {"d_ub_mm": 450.0, "heart_check_radial_mm": 0.0, "ring_shake_arc_mm": 0.0,
             "surface_check_radial_mm": 0.0, "rot_share": 0.0, "pith_ecc_mm": 10.0}]
    g = log_grade.grade_log(_report(ends=ends), [], {}, CFG)
    assert abs(g["visible"]["features"]["heart_check_share_of_d"] - 120 / 450) < 1e-3
    assert g["visible"]["grade"] == "C"                  # 0.27 of d: B allows 0.20, C 0.33


def test_by_group_names_the_defect_that_sets_the_grade():
    knots = [_knot(1, 30.0, surface=False)]
    g = log_grade.grade_log(_report(), knots, {"1": "dead"}, CFG)
    assert g["visible"]["by_group"]["knots"] == "A" and g["ct"]["by_group"]["knots"] == "C"
    assert g["ct"]["by_group"]["cracks"] == "A" and g["ct"]["by_group"]["diameter"] == "A"
