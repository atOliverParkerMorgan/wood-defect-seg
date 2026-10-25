"""Bark thinned where oak's rays show wood above the approved line (review 2, 2026-10-25)."""
import numpy as np

from wood_seg.annotation.bark import rays
from wood_seg.annotation.bark.layer import BARK, OUTSIDE, WOOD

SP = (0.7, 0.7, 0.5)
N, NZ = 300, 24
R_LOG, BARK_MM = 95.0, 4.0
AIR, WOOD_HU, BARK_HU = -1000.0, -150.0, -400.0


def _log(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = (np.mgrid[0:N, 0:N] - N / 2) * SP[0]
    r, th = np.hypot(yy, xx), np.arctan2(yy, xx)
    ct = np.full((N, N), AIR, np.float32)
    wood = r < R_LOG - BARK_MM
    ct[wood] = WOOD_HU
    # rays: narrow bright radial lines every 1.5 degrees through all the wood
    ray = (np.abs(((np.degrees(th) + 0.75) % 1.5) - 0.75) * np.pi / 180 * r) < 0.45
    ct[wood & ray] += 180.0
    bark = (r >= R_LOG - BARK_MM) & (r < R_LOG)
    ct[bark] = BARK_HU
    vol = np.repeat(ct[..., None], NZ, axis=2) + rng.normal(0, 25, (N, N, NZ)).astype(np.float32)
    return vol, r, th


def _layer(r, th, deep_sector_mm=0.0, a0=46.0, a1=54.0):
    """The approved layer: bark down to the true line, and *deep_sector_mm* deeper between *a0* and *a1* degrees."""
    line = np.full(r.shape, R_LOG - BARK_MM)
    sector = (np.degrees(th) > a0) & (np.degrees(th) < a1)
    line[sector] -= deep_sector_mm
    lay = np.where(r < R_LOG, WOOD, OUTSIDE).astype(np.uint8)
    lay[(r >= line) & (r < R_LOG)] = BARK
    return np.repeat(lay[..., None], NZ, axis=2), sector


def test_a_local_dip_into_wood_with_rays_moves_up_and_a_right_line_stays():
    ct, r, th = _log()
    layer, sector = _layer(r, th, deep_sector_mm=6.0)
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    z = NZ // 2
    gained = (layer[..., z] == BARK) & (new[..., z] == WOOD)
    band = sector & (r < R_LOG - BARK_MM - 1.0) & (r >= R_LOG - BARK_MM - 6.0)
    assert gained[band].mean() > 0.7                                  # the wood above the deep line is wood again
    assert not gained[~sector & (np.abs(np.degrees(th) - 50) > 15)].any()   # elsewhere the line stays
    assert not (gained & (r >= R_LOG - BARK_MM + 0.5)).any()           # the real bark stays bark
    assert st["bark_to_wood_vox"] > 0


def test_no_rays_no_trim():
    ct, r, th = _log()
    ct[:] = np.where(ct > -600, WOOD_HU, AIR) + np.random.default_rng(1).normal(0, 25, ct.shape).astype(np.float32)
    layer, _ = _layer(r, th, deep_sector_mm=6.0)
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    assert st["bark_to_wood_vox"] == 0


def test_a_wide_deep_sector_is_not_a_dip_and_stays():
    # the ray trim corrects local dips only: a whole sector drawn deeper stays as approved
    ct, r, th = _log()
    layer, sector = _layer(r, th, deep_sector_mm=6.0, a0=20.0, a1=110.0)
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    assert st["bark_to_wood_vox"] == 0


def test_wood_starts_under_a_lifted_bark_sheet_and_a_ruling_thins_the_bark():
    ct, r, th = _log()
    sheet = (r >= R_LOG - BARK_MM - 2.0) & (r < R_LOG - BARK_MM - 0.8) & (np.degrees(th) > 0) & (np.degrees(th) < 90)
    ct[sheet] = AIR                                                  # the bark lifted off over a quarter of the log
    layer, _ = _layer(r, th)
    deeper = (r >= R_LOG - BARK_MM - 6.0) & (r < R_LOG) & (np.degrees(th) > 0) & (np.degrees(th) < 90)
    layer[deeper] = BARK                                            # the approved line 4 mm under the sheet
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    z = NZ // 2
    under = (r < R_LOG - BARK_MM - 2.5) & (r >= R_LOG - BARK_MM - 5.5) & (np.degrees(th) > 15) & (np.degrees(th) < 75)
    assert (new[..., z][under] == WOOD).mean() > 0.9 and st["raw_cols"]["lift"] > 0
    # a ruling of 2 mm thins the bark everywhere else, but not above the sheet's bottom
    new2, st2 = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0, max_bark_mm=2.0)
    elsewhere = (r < R_LOG - 2.5) & (r >= R_LOG - BARK_MM + 0.5) & (np.degrees(th) < -20)
    assert (new2[..., z][elsewhere] == WOOD).mean() > 0.9


def test_a_single_slice_spike_of_the_line_is_flattened():
    ct, r, th = _log()
    layer, _ = _layer(r, th)
    spike = (r >= R_LOG - BARK_MM - 8.0) & (r < R_LOG) & (np.degrees(th) > 100) & (np.degrees(th) < 130)
    z = NZ // 2
    layer[..., z][spike] = BARK                                     # one slice's line 8 mm deeper over 30 degrees
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    deep = spike & (r < R_LOG - BARK_MM - 1.0)
    assert (new[..., z][deep] == WOOD).mean() > 0.9 and st["despiked_cols"] > 0
    assert (new[..., z - 2] == layer[..., z - 2]).all()            # the slices around it stay
