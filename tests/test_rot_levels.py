"""Rot outline levels, objects and proposals."""
import numpy as np

from wood_seg.annotation.rot import levels as L

ZOOMS = (0.8, 0.8, 0.4)


def _log(shape=(40, 40, 30)):
    """Labels of a log filling the volume except a 2-voxel air border."""
    v = np.zeros(shape, np.uint8)
    v[2:-2, 2:-2, :] = 1
    return v


def test_levels_are_nested():
    a, b = _log(), _log()
    a[10:20, 10:20, 5:10] = 3
    b[12:18, 12:18, 5:10] = 3
    b[25:28, 25:28, 5:10] = 3                       # only one model
    probs = [np.zeros(a.shape, np.uint8), np.zeros(a.shape, np.uint8)]
    probs[0][8:22, 8:22, 5:10] = 200
    probs[1][8:22, 8:22, 5:10] = 100
    lv = L.level_map([a, b], probs)
    assert (lv[12:18, 12:18, 5:10] == L.CORE).all()
    assert lv[10, 10, 6] == L.WIDE and lv[26, 26, 6] == L.WIDE
    assert lv[8, 8, 6] == L.SOFT and lv[30, 30, 6] == 0
    assert L.level_map([a, b]).max() == L.WIDE


def _describe(a, b, case="T"):
    lv = L.level_map([a, b])
    lab, n = L.objects(lv)
    cons = np.where((a == b), a, np.minimum(a, b))
    ct = np.zeros(a.shape, np.int16)
    return L.describe(case, lv, lab, n, cons, ct, ZOOMS, 2)


def test_kinds_one_model_and_small_knot_core():
    a, b = _log(), _log()
    a[25:28, 25:28, 5:10] = 3                       # one model only, in wood
    for v in (a, b):
        v[8:16, 8:16, 10:25] = 2                    # a knot ...
        v[11:13, 11:13, 12:23] = 3                  # ... with a 1.6 mm dark centre both models call rot
    recs = {tuple(r["bbox"][0]): r for r in _describe(a, b)}
    one = recs[(25, 28)]
    core = recs[(11, 13)]
    assert "one_model" in one["kinds"] and "small_knot_core" not in one["kinds"]
    assert "small_knot_core" in core["kinds"] and core["thickness_mm"] < 3
    assert L.propose_object(core, "wide") == "not rot"
    assert L.propose_object(one, "wide") == "wide"


def test_near_surface_and_dried_log_proposal():
    a, b = _log(), _log()
    a[2:6, 15:25, 5:25] = 3                         # under the surface, one model: 400 voxels x 0.256 mm3
    b[3:5, 17:23, 5:25] = 3
    recs = _describe(a, b, case="DUB_14")
    assert recs and all("near_surface" in r["kinds"] for r in recs)
    assert L.propose_log("DUB_14", recs) == "core"
    assert L.propose_log("DUB_2", recs) == "wide"


def test_samples_point_into_the_object():
    a, b = _log(), _log()
    a[10:20, 10:20, 5:10] = 3
    b[10:20, 10:20, 5:10] = 3
    lv = L.level_map([a, b])
    lab, n = L.objects(lv)
    (rec,) = L.describe("T", lv, lab, n, a, np.zeros(a.shape, np.int16), ZOOMS, 2)
    idx = np.unravel_index(np.array(rec["samples"]), a.shape)
    assert len(rec["samples"]) == L.N_SAMPLES and (lab[idx] == rec["k"]).all()
    assert rec["id"] == "T:r1" and rec["vol_mm3"]["core"] == rec["vol_mm3"]["wide"] > 0


def test_object_off_the_log_is_outside_and_proposed_not_rot():
    a, b = _log(), _log()
    a[0:2, 5:12, 5:15] = 3                          # on the scanner cradle, beside the log
    b[0:2, 5:12, 5:15] = 3
    a[15:20, 15:20, 5:15] = 3                       # a rotten core with a cavity, inside the log
    b[15:20, 15:20, 5:15] = 3
    envelope_src = np.zeros(a.shape, bool)
    envelope_src[2:-2, 2:-2, :] = True
    envelope_src[16:19, 16:19, 5:15] = False        # the cavity: air inside the log ...
    envelope_src[2:19, 17:18, 5:15] = False         # ... reached by a crack open to the surface
    a[2:15, 17:18, 5:15] = 3                         # the models call the crack in the rot rot too
    b[2:15, 17:18, 5:15] = 3
    lv = L.level_map([a, b])
    lab, n = L.objects(lv)
    recs = {tuple(r["bbox"][0]): r for r in L.describe("T", lv, lab, n, a, np.zeros(a.shape, np.int16), ZOOMS, 2,
                                                         log_material=envelope_src)}
    cradle, core = recs[(0, 2)], recs[(2, 20)]
    assert "outside_log" in cradle["kinds"] and L.propose_object(cradle, "wide") == "not rot"
    assert "outside_log" not in core["kinds"] and core["outside_frac"] == 0.0


def test_object_at_a_scan_end_is_scan_end_not_outside():
    a, b = _log(), _log()
    a[15:20, 15:20, 25:30] = 3                      # in slices the bark layer did not touch
    b[15:20, 15:20, 25:30] = 3
    material = np.zeros(a.shape, bool)
    material[2:-2, 2:-2, :25] = True                # slices 25-29: outside the valid range
    lv = L.level_map([a, b])
    lab, n = L.objects(lv)
    (rec,) = L.describe("T", lv, lab, n, a, np.zeros(a.shape, np.int16), ZOOMS, 2, log_material=material)
    assert "scan_end" in rec["kinds"] and "outside_log" not in rec["kinds"]
