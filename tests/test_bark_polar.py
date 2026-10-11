"""Candidate D: the boundary under the bark, solved in a polar frame (DUB_14-like phantom)."""
import numpy as np
import pytest

from bark_phantom import furrowed_slice
from wood_seg.annotation.bark import polar, surface


@pytest.fixture(scope="module")
def solved():
    s = furrowed_slice()
    thr = surface.air_threshold(s["img"])
    g = surface.slice_geometry(s["img"], thr, s["sp"])
    costs = polar.slice_costs(s["img"], thr, g.outline, s["sp"])
    pb = polar.solve_slices([costs])[0]
    return s, g, pb


def _deg(pb):
    return np.degrees(pb.frame.theta)


def _away(deg, centres, w):
    return np.all([np.abs((deg - c + 180) % 360 - 180) > w for c in centres], axis=0)


def test_boundary_is_the_cambium_under_the_furrows(solved):
    s, _, pb = solved
    deg = _deg(pb)
    t = pb.frame.theta
    # the frame is centred on the outline, not on the phantom's centre: compare absolute positions
    y = pb.frame.centre[0] + pb.radius * np.sin(t) - (np.array(s["img"].shape[0]) - 1) / 2 * s["sp"][0]
    x = pb.frame.centre[1] + pb.radius * np.cos(t) - (np.array(s["img"].shape[1]) - 1) / 2 * s["sp"][1]
    true_r = s["cambium"](np.arctan2(y, x) % (2 * np.pi))
    err = np.hypot(y, x) - true_r
    bark = (deg >= 65) & _away(deg, [0, 60, s["crack_deg"]], 5)
    assert np.mean(pb.has_bark[bark]) >= 0.97
    assert np.mean(np.abs(err[bark]) <= 1.0) >= 0.9          # not at the furrow bottoms (5 mm too shallow)
    assert np.mean(err[bark] < -6.0) <= 0.03                  # nor at the sapwood/heartwood step 12 mm down


def test_bare_smooth_sector_has_no_bark(solved):
    s, _, pb = solved
    deg = _deg(pb)
    bare = (deg >= 5) & (deg < 55)
    assert np.mean(~pb.has_bark[bare]) >= 0.95


def test_boundary_goes_under_an_air_sheet(solved):
    s, _, pb = solved
    deg = _deg(pb)
    sel = (deg >= 203) & (deg < 212)
    t = pb.frame.theta[sel]
    y = pb.frame.centre[0] + pb.radius[sel] * np.sin(t) - (s["img"].shape[0] - 1) / 2 * s["sp"][0]
    x = pb.frame.centre[1] + pb.radius[sel] * np.cos(t) - (s["img"].shape[1] - 1) / 2 * s["sp"][1]
    assert np.all(np.hypot(y, x) <= s["cambium"](np.arctan2(y, x) % (2 * np.pi)) + 0.75)


def test_rough_surface_overrides_models_that_see_no_bark(solved):
    s, g, _ = solved
    thr = surface.air_threshold(s["img"])
    costs = polar.slice_costs(s["img"], thr, g.outline, s["sp"], model_mm=np.zeros(len(g.outline)))
    pb = polar.solve_slices([costs])[0]
    deg = _deg(pb)
    assert np.mean(pb.has_bark[(deg >= 65) & _away(deg, [s["crack_deg"]], 5)]) >= 0.97


def test_outline_depths_follow_the_normals(solved):
    s, g, pb = solved
    d = polar.outline_depths(pb, g.outline, g.normals, s["sp"])
    pts = g.outline * np.asarray(s["sp"])
    c = (np.array(s["img"].shape) - 1) / 2 * np.asarray(s["sp"])
    th = np.arctan2(pts[:, 0] - c[0], pts[:, 1] - c[1]) % (2 * np.pi)
    deg = np.degrees(th)
    r_out = np.hypot(*(pts - c).T)
    bark = (deg >= 65) & _away(deg, [0, 60, s["crack_deg"], 207], 6)
    expect = r_out - s["cambium"](th)                          # outline to cambium, ~radial normals
    assert np.mean(np.abs(d[bark] - expect[bark]) <= 1.5) >= 0.85
    assert np.mean(d[(deg >= 8) & (deg < 52)] == 0) >= 0.95
