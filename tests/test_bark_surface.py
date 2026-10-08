"""Outer surface, depth profiles and back-projection of the bark layer."""
import numpy as np

from wood_seg.annotation.bark.surface import air_threshold, layer_mask, profiles, slice_geometry

SP = (0.766, 0.766)


def disc(radius_mm, shape=(160, 160), grey=1000.0):
    yy, xx = np.indices(shape)
    c = (np.array(shape) - 1) / 2
    r = np.hypot((yy - c[0]) * SP[0], (xx - c[1]) * SP[1])
    sl = np.where(r <= radius_mm, grey, 0.0)
    return sl + np.random.default_rng(0).normal(0, 5, shape)


def add_blob(sl, distance_mm, grey, radius_mm=40.0, size_mm=(3.0, 6.0)):
    """A small rectangle *distance_mm* outside a centred disc of *radius_mm*, to its right."""
    c = (np.array(sl.shape) - 1) / 2
    x0 = int(round(c[1] + (radius_mm + distance_mm) / SP[1]))
    h, w = int(round(size_mm[1] / SP[0])), int(round(size_mm[0] / SP[1]))
    y0 = int(round(c[0])) - h // 2
    sl[y0:y0 + h, x0:x0 + w] = grey


def test_disc_outline_and_depth():
    sl = disc(40.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    arc = np.linalg.norm(np.diff(g.outline * SP, axis=0), axis=1)
    assert abs(np.median(arc) - 0.5) < 0.05
    P, valid = profiles(sl, g, SP)
    assert P.shape == (len(g.outline), 121) and valid[:, :100].all()


def test_profile_invalid_past_medial_axis():
    sl = disc(10.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    _, valid = profiles(sl, g, SP)
    assert valid[:, :30].all() and not valid[:, 60:].any()


def test_fragment_within_10mm_is_found():
    sl = disc(40.0)
    add_blob(sl, distance_mm=5.0, grey=600.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    assert g.fragments.sum() > 0 and not (g.fragments & g.log).any()


def test_bright_component_is_not_a_fragment():
    sl = disc(40.0)
    add_blob(sl, distance_mm=5.0, grey=2000.0)
    assert slice_geometry(sl, air_threshold(sl), SP).fragments.sum() == 0


def test_far_component_is_not_a_fragment():
    sl = disc(40.0)
    add_blob(sl, distance_mm=15.0, grey=600.0)
    assert slice_geometry(sl, air_threshold(sl), SP).fragments.sum() == 0


def test_empty_slice_returns_none():
    assert slice_geometry(np.zeros((50, 50)), 0.5, SP) is None


def test_layer_mask_back_projects_depths():
    sl = disc(40.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    m = layer_mask(g, np.full(len(g.outline), 5.0), SP)
    assert m.any() and (g.edt[m] <= 5.5).all() and (g.edt[g.log & ~m] > 4.5).all()
    assert not layer_mask(g, np.zeros(len(g.outline)), SP).any()


def test_layer_mask_includes_fragments_whole():
    sl = disc(40.0)
    add_blob(sl, distance_mm=5.0, grey=600.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    m = layer_mask(g, np.full(len(g.outline), 5.0), SP)
    assert m[g.fragments].all()


def test_air_threshold_constant_volume():
    assert air_threshold(np.ones((4, 4, 4))) is None
