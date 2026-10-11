"""Per-log bark pipeline on synthetic logs with known geometry."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from bark_phantom import layer_volume_for_test, make_log, near, toy_result  # noqa: E402
from wood_seg.annotation.bark.pipeline import BarkResult, run_log, sectors  # noqa: E402

# The smoothness limit (0.5 mm per 0.5 mm of outline) turns the bare sector's abrupt edges
# (jumps of 6 and 9.5 mm) into ramps; points within 10 degrees of those edges are not scored.
# Thresholds sit just under what the method reaches here (2026-10-10: 95.3 % within 1 mm, bias
# -0.12 mm, sapwood in layer 3.1 %, bare sector 100 %). The 21 annotated parts against CVAT are
# the real-data check (docs/AGENTIC_ANNOTATION.md, "Bark as a layer").
EDGES = [0.0, 60.0]


@pytest.fixture(scope="module")
def disc():
    log = make_log()
    res, ex = run_log(log["ct"], 2, log["spacing"], log["voters"], case="T")
    return log, res, ex


def _truth(log, res):
    return np.concatenate([log["thickness"](res.angle[res.part(i)]) for i in range(len(res.slices))])


def test_phantom_thickness_recovered(disc):
    log, res, _ = disc
    th = _truth(log, res)
    keep = ~near(res.angle, log["notch_angles"], deg=10) & ~near(res.angle, EDGES, deg=10)
    deg = np.degrees(res.angle) % 360
    keep_a = keep & ~((deg >= 115) & (deg < 185))          # where the phantom's models call sapwood bark
    for cand, sel in (("B", keep), ("A", keep_a)):
        err = res.depth[cand][sel] - th[sel]
        assert np.mean(np.abs(err) <= 1.0) >= 0.90, cand
        assert abs(err.mean()) <= 0.5, cand


def test_phantom_sapwood_band_not_bark(disc):
    log, res, _ = disc
    layer = layer_volume_for_test(log["ct"], res, "B")         # the classical candidate
    sap = log["masks"]["sapwood"]
    assert (layer & sap).sum() <= 0.06 * sap.sum()
    # where the voters wrongly call the sapwood band bark (120-180 deg), A does not follow them
    deg = np.degrees(res.angle) % 360
    voted = (deg >= 125) & (deg < 175)
    th = _truth(log, res)
    assert np.mean(res.depth["B"][voted] <= th[voted] + 1.5) >= 0.95


def test_phantom_bare_sector_and_fragment(disc):
    log, res, _ = disc
    deg = np.degrees(res.angle) % 360
    bare = (deg >= 10) & (deg < 50)
    assert np.mean(res.depth["A"][bare] == 0) >= 0.95 and np.mean(res.depth["B"][bare] == 0) >= 0.95
    # fragment voxels whose noise drops them below the air threshold are air, not bark
    assert layer_volume_for_test(log["ct"], res, "A")[log["masks"]["fragment"]].mean() >= 0.80


def test_examples_returned_for_the_pool(disc):
    from wood_seg.annotation.bark.score import BARK, OUTER, WOOD

    _, res, (X, y) = disc
    assert X.shape[1] == 3 and 0 < (y == BARK).sum() <= 20000 and (y == WOOD).sum() <= 20000
    assert 0 < (y == OUTER).sum() <= 20000          # outer wood from the bare sector reaches the classifier
    assert not res.pooled


def test_result_round_trips(disc, tmp_path):
    _, res, _ = disc
    res.save(tmp_path / "b.npz")
    back = BarkResult.load(tmp_path / "b.npz")
    assert (back.slices == res.slices).all() and np.allclose(back.depth["B"], res.depth["B"])
    assert back.axis == 2 and back.spacing == res.spacing


def test_run_log_skips_empty_slices():
    log = make_log()
    log["ct"][..., :3] = 0
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    assert res.slices.min() == 3


def test_run_log_respects_range():
    log = make_log()
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"], start=4, end=20)
    assert res.slices.min() == 4 and res.slices.max() == 19


def test_peanut_section_keeps_accuracy():
    log = make_log(peanut=True)
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    convex = ~near(res.angle, log["notch_angles"], deg=25)
    th = _truth(log, res)
    assert np.mean(np.abs(res.depth["A"][convex] - th[convex]) <= 1.0) >= 0.9


def test_sectors_list_distinct_options():
    res = toy_result(depth_A=np.full(400, 5.0), depth_B=np.r_[np.full(200, 5.0), np.full(200, 9.0)])
    s = sectors(res, "T")
    # D first; a classical line that differs from D is an option, but not by itself a dispute
    assert any(x["options"] == ["D", "B"] and not x["disputed"] for x in s)
    assert any(x["options"] == ["D"] for x in s)
    assert all(x["id"].startswith("T:a") and ":z0" in x["id"] for x in s)
    assert sum(x["n_points"] for x in s) == 400


def test_slice_of_is_a_view_of_fortran_volumes():
    from wood_seg.annotation.bark.pipeline import slice_of

    vol = np.asfortranarray(np.arange(4 * 5 * 6).reshape(4, 5, 6))
    for axis in range(3):
        for z in (0, 3):
            s = slice_of(vol, axis, z)
            assert np.array_equal(s, np.take(vol, z, axis=axis)) and np.shares_memory(s, vol)


def test_candidate_a_follows_the_models(disc):
    log, res, _ = disc
    deg = np.degrees(res.angle) % 360
    voted = (deg >= 125) & (deg < 175)                     # models say bark down to the sapwood band's end
    th = _truth(log, res)
    assert np.mean(res.depth["A"][voted] >= th[voted] + 6.0) >= 0.9
    assert res.spread is not None and len(res.spread) == len(res.angle)


def test_voter_depth_tolerates_small_gaps():
    from wood_seg.annotation.bark.pipeline import voter_depth

    t = np.arange(121) * 0.25
    lab = np.zeros((4, 121))
    lab[0, t < 8] = 4
    lab[0, (t >= 4) & (t < 4.5)] = 1                       # a 0.5 mm gap inside the bark
    lab[1, (t >= 3) & (t < 8)] = 4                          # starts too deep: not surface bark
    lab[3, t < 5] = 4
    lab[3, (t >= 5) & (t < 7)] = 1                          # a 2 mm gap ends the bark
    lab[3, (t >= 7) & (t < 9)] = 4
    assert voter_depth(lab).tolist() == [8.0, 0.0, 0.0, 5.0]


def test_sectors_dispute_where_d_and_a_differ():
    A = np.r_[np.zeros(100), np.full(300, 5.0)]
    D = np.r_[np.full(100, 9.0), np.full(100, 5.0), np.full(100, 9.0), np.full(100, 6.0)]
    s = {x["a"]: x for x in sectors(toy_result(depth_A=A, depth_B=np.full(400, 6.0), depth_D=D), "T")}
    assert s[0]["disputed"] and s[1]["disputed"]            # the models see no bark where D does
    assert s[4]["disputed"] and s[5]["disputed"]            # D is 4 mm deeper than the models
    assert not s[2]["disputed"] and not s[3]["disputed"] and not s[7]["disputed"]
    assert all(x["options"][0] == "D" for x in s.values())


def test_default_line_follows_how_much_bark_the_models_miss():
    from wood_seg.annotation.bark.pipeline import default_line

    D = np.full(400, 9.0)
    assert default_line(toy_result(depth_A=np.r_[np.zeros(200), np.full(200, 9.0)], depth_B=D, depth_D=D)) == "D"
    assert default_line(toy_result(depth_A=np.r_[np.zeros(40), np.full(360, 14.0)], depth_B=D, depth_D=D)) == "A"
    # the models see bark but at erratic depths (into the dark sapwood band, DUB_16): D
    erratic = np.tile([3.0, 20.0], 200)
    assert default_line(toy_result(depth_A=erratic, depth_B=D, depth_D=D)) == "D"
    steady = np.full(400, 13.0)                               # a steady offset (two-layer bark, dub_11): A
    assert default_line(toy_result(depth_A=steady, depth_B=D, depth_D=D)) == "A"


def test_candidate_d_recovers_the_phantom_bark(disc):
    log, res, _ = disc
    th = _truth(log, res)
    keep = ~near(res.angle, log["notch_angles"], deg=10) & ~near(res.angle, EDGES, deg=10)
    err = res.depth["D"][keep] - th[keep]
    assert np.mean(np.abs(err) <= 1.0) >= 0.85 and abs(np.median(err)) <= 0.5
    deg = np.degrees(res.angle) % 360
    assert np.mean(res.depth["D"][(deg >= 10) & (deg < 50)] == 0) >= 0.9     # bare, smooth, models agree


def test_bark_mask_matches_the_layer_volume(disc):
    from wood_seg.annotation.bark.layer import BARK as LAYER_BARK, layer_volume
    from wood_seg.annotation.bark.pipeline import bark_mask

    log, res, _ = disc
    m = bark_mask(log["ct"], res, res.depth["A"], "T")
    assert m.any() and (m == (layer_volume(log["ct"], res, res.depth["A"], "T") == LAYER_BARK)).all()
