import numpy as np
import pytest

from wood_seg.annotation.scan_range import (
    apply_ignore,
    cross_section_areas,
    effective_range,
    outside_fraction,
    valid_range,
)


def _log_profile(n=200, full=1000.0, ramp=12):
    a = np.full(n, full)
    a[:ramp] = np.linspace(50, 0.8 * full, ramp)
    a[-ramp:] = np.linspace(0.8 * full, 50, ramp)
    return a


def test_valid_range_cuts_partial_ends_plus_margin():
    # slice_mm=0.74 -> a 5 mm margin is 7 slices
    assert valid_range(_log_profile(), slice_mm=0.74) == (12 + 7, 200 - 12 - 7)


def test_valid_range_full_ends_untouched():
    assert valid_range(np.full(150, 900.0), slice_mm=0.4) == (0, 150)


def test_valid_range_ignores_taper():
    # 30 % linear taper, no partial ends
    assert valid_range(np.linspace(1000, 700, 300), slice_mm=0.5) == (0, 300)


def test_valid_range_ignores_interior_dip():
    a = np.full(120, 800.0)
    a[60] = 100.0
    assert valid_range(a, slice_mm=0.5) == (0, 120)


def test_areas_constant_volume():
    ct = np.full((20, 20, 10), 5, np.int16)
    areas = cross_section_areas(ct, 2)
    assert areas.shape == (10,)
    assert valid_range(areas, slice_mm=0.5) == (0, 10)


def test_areas_count_only_the_largest_region():
    ct = np.zeros((40, 40, 6), np.int16)
    ct[5:25, 5:25, :] = 1000
    ct[35:38, 35:38, :] = 1000
    assert np.all(cross_section_areas(ct, 2) == 400)


def test_effective_range_uses_override_and_rejects_bad_override():
    doc = {"n_slices": 100, "start": 5, "end": 95}
    assert effective_range(doc) == (5, 95)
    assert effective_range({**doc, "override": {"start": 10, "end": 90}}) == (10, 90)
    for bad in ({"start": 50, "end": 50}, {"start": -1, "end": 90}, {"start": 0, "end": 101}):
        with pytest.raises(ValueError, match="DUB_X"):
            effective_range({**doc, "override": bad}, case="DUB_X")


def test_apply_ignore_and_outside_fraction():
    lab = np.ones((4, 4, 10), np.uint8)
    out = apply_ignore(lab, 2, 2, 8)
    assert (out[..., :2] == 7).all() and (out[..., 8:] == 7).all() and (out[..., 2:8] == 1).all()
    assert (lab == 1).all()
    assert outside_fraction([[0, 4], [0, 4], [0, 4]], 2, 2, 8) == 0.5
