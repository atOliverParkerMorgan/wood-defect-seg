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
    err = res.depth["A"][keep] - th[keep]
    assert np.mean(np.abs(err) <= 1.0) >= 0.93
    assert abs(err.mean()) <= 0.5


def test_phantom_sapwood_band_not_bark(disc):
    log, res, _ = disc
    layer = layer_volume_for_test(log["ct"], res, "A")
    sap = log["masks"]["sapwood"]
    assert (layer & sap).sum() <= 0.06 * sap.sum()
    # where the voters wrongly call the sapwood band bark (120-180 deg), A does not follow them
    deg = np.degrees(res.angle) % 360
    voted = (deg >= 125) & (deg < 175)
    th = _truth(log, res)
    assert np.mean(res.depth["A"][voted] <= th[voted] + 1.5) >= 0.95


def test_phantom_bare_sector_and_fragment(disc):
    log, res, _ = disc
    deg = np.degrees(res.angle) % 360
    bare = (deg >= 10) & (deg < 50)
    assert np.mean(res.depth["A"][bare] == 0) >= 0.95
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


def test_sectors_flag_disagreement():
    res = toy_result(depth_A=np.full(400, 5.0), depth_B=np.r_[np.full(200, 5.0), np.full(200, 9.0)])
    s = sectors(res, "T")
    assert any(x["disputed"] and x["options"] == ["A", "B"] for x in s)
    assert any(not x["disputed"] and x["options"] == ["A"] for x in s)
    assert all(x["id"].startswith("T:a") and ":z0" in x["id"] for x in s)
    assert sum(x["n_points"] for x in s) == 400


def test_slice_of_is_a_view_of_fortran_volumes():
    from wood_seg.annotation.bark.pipeline import slice_of

    vol = np.asfortranarray(np.arange(4 * 5 * 6).reshape(4, 5, 6))
    for axis in range(3):
        for z in (0, 3):
            s = slice_of(vol, axis, z)
            assert np.array_equal(s, np.take(vol, z, axis=axis)) and np.shares_memory(s, vol)
